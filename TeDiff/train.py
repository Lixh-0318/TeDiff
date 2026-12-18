import argparse
import os
import random
import warnings

import numpy as np
import scipy
import torch
import torch.optim as optim
from sklearn.preprocessing import normalize

from losses.cross_modal_loss import CrossModalLoss
from losses.supcon_loss import SupConLoss
from models.image_encoder import Img_encoder
from models.pt_encoder import Pt_encoder
from tools.dataset import ModelNet_Dataset, collate_fn
from tools.feature_config import resolve_feature_dims


warnings.filterwarnings('ignore', category=FutureWarning)


def build_criteria(args, inst_temp=0.1, supcon_temp=0.1):
    """Build the two training criteria.

    ``--lambda_cross`` switches from the released weighting convention to the
    formulation written in the paper:

        L_intra  = L_I + L_P + L_D                            (Eq. 2, summed)
        L_cross  = L_IP + L_ID                                (Eq. 4, summed)
        L_train  = L_intra + lambda_cross * L_cross           (Eq. 5)

    With ``--lambda_cross`` the cross-modal term uses the Eq. (3) denominator
    (only the other modality) and SupConLoss drops its
    ``temperature / base_temperature`` factor so that Eq. (1) is exact.
    Without it the released behaviour is reproduced bit for bit.
    """
    if getattr(args, 'lambda_cross', None) is not None:
        inst = CrossModalLoss(temp=inst_temp, denominator='modal',
                              two_directions=False)
        intra = SupConLoss(temperature=supcon_temp,
                           base_temperature=supcon_temp)
    else:
        inst = CrossModalLoss(temp=inst_temp)
        intra = SupConLoss(temperature=supcon_temp)
    return inst.cuda(), intra.cuda()


def train_epoch(args, epoch, img_net, pt_net, data_loader,
                optimizer_img, optimizer_pt,
                inst_criterion, intra_criterion):
    img_net.train()
    pt_net.train()
    iteration = epoch * len(data_loader)
    for data in data_loader:
        img_list, pt_feat, target, _, _ = data

        img_feat_pre = img_list.float().cuda()
        if not isinstance(pt_feat, tuple):
            raise TypeError("TeDiff requires paired PC and depth features")
        pt_feat = (
            pt_feat[0].float().cuda(),
            pt_feat[1].float().cuda()
        )
        target = target.cuda()

        optimizer_img.zero_grad()
        optimizer_pt.zero_grad()

        img_feat = img_net(img_feat_pre)
        pt_out = pt_net(pt_feat)

        if not isinstance(pt_out, tuple):
            raise TypeError("TeDiff point encoder must return two projected branches")
        pt_feat_a, pt_feat_b = pt_out
        inst_a = inst_criterion(torch.cat((img_feat, pt_feat_a), dim=0))
        inst_b = inst_criterion(torch.cat((img_feat, pt_feat_b), dim=0))

        intra_img_loss = intra_criterion(img_feat, target)
        intra_a_loss = intra_criterion(pt_feat_a, target)
        intra_b_loss = intra_criterion(pt_feat_b, target)

        lambda_cross = getattr(args, 'lambda_cross', None)
        if lambda_cross is not None:
            # Eq. (2), (4) and (5): the branch losses are summed, not averaged
            inst_loss = inst_a + inst_b
            intra_loss = intra_img_loss + intra_a_loss + intra_b_loss
            loss = intra_loss + lambda_cross * inst_loss
        else:
            inst_loss = (inst_a + inst_b) / 2.0
            intra_loss = (intra_img_loss + intra_a_loss + intra_b_loss) / 3.0
            loss = args.w_inst_c * inst_loss + args.w_intra * intra_loss

        loss.backward()
        optimizer_img.step()
        optimizer_pt.step()

        if iteration % args.per_print == 0:
            print("[%d] Loss: %.4f  Inst: %.4f  Intra: %.4f" %
                  (iteration, loss.item(), inst_loss.item(), intra_loss.item()))

        iteration += 1

def calc_map_from_dist(dist, label_test):
    order_all = dist.argsort()
    numcases = dist.shape[0]
    res = []
    for i in range(numcases):
        order = order_all[i]
        p, r = 0.0, 0.0
        for j in range(numcases):
            if label_test[i] == label_test[order[j]]:
                r += 1
                p += r / (j + 1)
        res.append(p / r if r > 0 else 0)
    return np.mean(res)


def fx_calc_map_label(view_1, view_2, label_test):
    dist = scipy.spatial.distance.cdist(view_1, view_2, 'cosine')
    return calc_map_from_dist(dist, label_test)


def topk_affinity(sim, k=25, tau=0.1):
    k = min(k, sim.shape[1])
    idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    rows = np.arange(sim.shape[0])[:, None]
    logits = np.full_like(sim, -1e9)
    logits[rows, idx] = sim[rows, idx] / tau
    logits = logits - logits.max(axis=1, keepdims=True)
    aff = np.exp(logits)
    aff = aff / (aff.sum(axis=1, keepdims=True) + 1e-12)
    return aff


def diffuse_gallery(gallery_eval, k=25, diffusion_lambda=1.0, tau=0.1,
                    steps=5):
    if k <= 0 or diffusion_lambda <= 0 or steps <= 0:
        return gallery_eval

    sim = gallery_eval @ gallery_eval.T
    A = topk_affinity(sim, k=k, tau=tau)
    base = gallery_eval.copy()
    prop = gallery_eval.copy()

    for _ in range(steps):
        prop = diffusion_lambda * (A @ prop) + (1.0 - diffusion_lambda) * base
        prop = normalize(prop, norm='l2', axis=1)

    return prop


def query_refine(query_eval, gallery_eval, k=5, beta=0.05):
    """Refine each query with the mean of its top-k cross-modal gallery neighbors."""
    if k <= 0 or beta <= 0:
        return query_eval

    sim_q2g = query_eval @ gallery_eval.T
    k = min(k, sim_q2g.shape[1])
    idx = np.argpartition(-sim_q2g, k - 1, axis=1)[:, :k]
    C_q2g = np.zeros_like(sim_q2g)
    rows = np.arange(sim_q2g.shape[0])[:, None]
    C_q2g[rows, idx] = 1.0 / float(k)
    
    query_from_gallery = C_q2g @ gallery_eval
    query_refined = (1.0 - beta) * query_eval + beta * query_from_gallery
    query_refined = normalize(query_refined, norm='l2', axis=1)
    
    return query_refined


def collect_eval_features(img_net, pt_net, eval_loader):
    img_net.eval()
    pt_net.eval()

    feat_dim = 256
    img_feat_list = np.zeros((len(eval_loader.dataset), feat_dim))
    pt_feat_list = np.zeros((len(eval_loader.dataset), feat_dim))
    pt_feat_b_list = None
    label = np.zeros((len(eval_loader.dataset)))

    iteration = 0
    with torch.no_grad():
        for data in eval_loader:
            img_list, pt_feat, _, ori_label, _ = data
            batch_size = ori_label.shape[0]

            img_feat_avg = img_list.float().cuda()
            if not isinstance(pt_feat, tuple):
                raise TypeError("TeDiff requires paired PC and depth features")
            pt_feat = (
                pt_feat[0].float().cuda(),
                pt_feat[1].float().cuda()
            )

            img_feat = img_net(img_feat_avg)
            pt_out = pt_net(pt_feat)

            img_feat_list[iteration:iteration + batch_size, :] = img_feat.cpu().numpy()
            if not isinstance(pt_out, tuple):
                raise TypeError("TeDiff point encoder must return two projected branches")
            if pt_feat_b_list is None:
                pt_feat_b_list = np.zeros((len(eval_loader.dataset), feat_dim))
            pt_feat_list[iteration:iteration + batch_size, :] = pt_out[0].cpu().numpy()
            pt_feat_b_list[iteration:iteration + batch_size, :] = pt_out[1].cpu().numpy()
            label[iteration:iteration + batch_size] = ori_label.numpy()
            iteration += batch_size

    return img_feat_list, (pt_feat_list, pt_feat_b_list), label


def test(args, epoch, img_net, pt_net, eval_loader):
    img_feat, pt_feat, label = collect_eval_features(img_net, pt_net, eval_loader)
    img_eval = normalize(img_feat, norm='l2', axis=1)
    pt_eval_a = normalize(pt_feat[0], norm='l2', axis=1)
    pt_eval_b = normalize(pt_feat[1], norm='l2', axis=1)
    pt_eval = args.late_alpha * pt_eval_a + (1.0 - args.late_alpha) * pt_eval_b
    pt_eval = normalize(pt_eval, norm='l2', axis=1)


    pt_gallery_diffused = diffuse_gallery(
        pt_eval, 
        k=args.diffusion_k, 
        diffusion_lambda=args.diffusion_lambda, 
        tau=args.diffusion_tau, 
        steps=args.diffusion_steps
    )
    
    img_query_refined = query_refine(
        img_eval, 
        pt_gallery_diffused, 
        k=args.cross_diffusion_k, 
        beta=args.cross_diffusion_beta
    )
    i2p = fx_calc_map_label(img_query_refined, pt_gallery_diffused, label)

   
    img_gallery_diffused = diffuse_gallery(
        img_eval, 
        k=args.diffusion_k, 
        diffusion_lambda=args.diffusion_lambda, 
        tau=args.diffusion_tau, 
        steps=args.diffusion_steps
    )
   
    pt_query_refined = query_refine(
        pt_eval, 
        img_gallery_diffused, 
        k=args.cross_diffusion_k, 
        beta=args.cross_diffusion_beta
    )
    p2i = fx_calc_map_label(pt_query_refined, img_gallery_diffused, label)

    print("Eval Epoch %d: I2P: %.2f, P2I: %.2f" % (epoch, i2p * 100, p2i * 100))
    return i2p * 100, p2i * 100


def training(args):
    os.makedirs(args.save, exist_ok=True)

    resolve_feature_dims(args)
    print(">>> [MN40 CONFIG] backbone=%s | point_features=PC+Depth" %
          args.feat_backbone)

    if torch.cuda.is_available():
        torch.cuda.init()

    img_net = Img_encoder(input_dim=args.img_pre_extracted_dim).cuda()
    pt_net = Pt_encoder(pc_dim=args.pc_pre_extracted_dim,
                        depth_dim=args.depth_pre_extracted_dim).cuda()

    inst_criterion, intra_criterion = build_criteria(args)

    optimizer_img = optim.Adam(img_net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    optimizer_pt = optim.Adam(pt_net.parameters(), lr=args.lr_pt, weight_decay=args.weight_decay)

    train_set = ModelNet_Dataset(
        dataset_dir=args.dataset_dir,
        partition='train',
        img_feat_name=args.img_feat_name,
        pc_feat_name=args.pc_feat_name,
        depth_feat_name=args.depth_feat_name,
    )
    eval_set = ModelNet_Dataset(
        dataset_dir=args.dataset_dir,
        partition='test',
        img_feat_name=args.img_feat_name,
        pc_feat_name=args.pc_feat_name,
        depth_feat_name=args.depth_feat_name,
    )

    data_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                                              num_workers=4, collate_fn=collate_fn)
    eval_data_loader = torch.utils.data.DataLoader(eval_set, batch_size=args.eval_batch_size,
                                                   shuffle=False, num_workers=0,
                                                   collate_fn=collate_fn)

    print("Train batches: %d, Test batches: %d" % (len(data_loader), len(eval_data_loader)))

    best = {"i2p": 0.0, "p2i": 0.0, "mean": 0.0, "epoch": 0}

    for epoch in range(args.epochs):
        if epoch > 0 and epoch % args.lr_step == 0:
            for opt in [optimizer_img, optimizer_pt]:
                for param_group in opt.param_groups:
                    param_group['lr'] *= 0.1

        train_epoch(args, epoch, img_net, pt_net, data_loader,
                    optimizer_img, optimizer_pt,
                    inst_criterion, intra_criterion)

        if epoch % 5 == 0:
            i2p, p2i = test(args, epoch, img_net, pt_net, eval_data_loader)
            mean = (i2p + p2i) / 2.0
            if mean > best["mean"]:
                best = {"i2p": i2p, "p2i": p2i,
                        "mean": mean, "epoch": epoch}
                torch.save(img_net.state_dict(), os.path.join(args.save, 'best-img_net.pth'))
                torch.save(pt_net.state_dict(), os.path.join(args.save, 'best-pt_net.pth'))

    print("\n" + "*" * 40)
    print("           TRAINING FINISHED")
    print("-" * 40)
    print("BEST TeDiff (Epoch %d): I2P: %.2f | P2I: %.2f | Mean: %.2f" %
          (best["epoch"], best["i2p"], best["p2i"], best["mean"]))
    print("*" * 40 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train TeDiff on OS-MN40-CMR')
    parser.add_argument('--dataset_dir', type=str, default='/home/data/openset-data/OS-MN40-CMR')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--eval_batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--lr_pt', type=float, default=0.001)
    parser.add_argument('--lr_step', type=int, default=100)
    parser.add_argument('--w_inst_c', type=float, default=1.5)
    parser.add_argument('--w_intra', type=float, default=1.0)
    parser.add_argument('--lambda_cross', type=float, default=None,
                        help='paper Eq. (5) weight: L = L_intra + lambda * L_cross. '
                             'When given it overrides --w_inst_c/--w_intra and also '
                             'switches to the Eq. (1)-(4) loss definitions and '
                             'denominators; leave it unset to reproduce the released runs.')
    parser.add_argument('--weight_decay', type=float, default=1e-3)
    parser.add_argument('--per_print', type=int, default=20)
    parser.add_argument('--save', type=str, default='./checkpoints_final_v4/mn40_b16_full')
    parser.add_argument('--img_feat_name', type=str, default=None)
    parser.add_argument('--img_pre_extracted_dim', type=int, default=None)
    parser.add_argument('--pc_feat_name', type=str, default=None)
    parser.add_argument('--depth_feat_name', type=str, default=None)
    parser.add_argument('--pc_pre_extracted_dim', type=int, default=None)
    parser.add_argument('--depth_pre_extracted_dim', type=int, default=None)
    parser.add_argument('--feat_backbone', type=str, default='b16',
                        choices=['b16', 'bigG14'])
    parser.add_argument('--late_alpha', type=float, default=0.5,
                        help='PC weight for late feature fusion; depth weight is 1-alpha.')
    parser.add_argument('--diffusion_k', type=int, default=25)
    parser.add_argument('--diffusion_lambda', type=float, default=1.0)
    parser.add_argument('--diffusion_tau', type=float, default=0.1)
    parser.add_argument('--diffusion_steps', type=int, default=5)
    parser.add_argument('--cross_diffusion_k', type=int, default=25)
    parser.add_argument('--cross_diffusion_beta', type=float, default=1.0)
    args = parser.parse_args()

    random.seed(2000)
    np.random.seed(2000)
    torch.manual_seed(2000)
    training(args)
