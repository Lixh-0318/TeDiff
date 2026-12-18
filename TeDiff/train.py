import argparse
import os
import random
import warnings

import numpy as np
import scipy
import torch
import torch.optim as optim

from losses.cross_modal_loss import CrossModalLoss
from losses.supcon_loss import SupConLoss
from models.image_encoder import Img_encoder
from models.pt_encoder import Pt_encoder
from tools.dataset import ModelNet_Dataset, collate_fn
from tools.feature_config import resolve_feature_dims
from tools.metrics import mean_average_precision
from tools.retrieval import (  # noqa: F401  (re-exported for train_modelnet10/train_abo)
    collect_eval_features,
    diffuse_gallery,
    query_refine,
    test,
    topk_affinity,
)


warnings.filterwarnings('ignore', category=FutureWarning)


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
        inst_loss = (inst_a + inst_b) / 2.0

        intra_img_loss = intra_criterion(img_feat, target)
        intra_a_loss = intra_criterion(pt_feat_a, target)
        intra_b_loss = intra_criterion(pt_feat_b, target)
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
    """Mean average precision (kept for backward compatibility).

    The vectorised implementation lives in ``tools.metrics.mean_average_precision``
    and returns the same numbers ~10x faster on OS-MN40-CMR (9,487 queries).
    """
    return mean_average_precision(dist, label_test)


def fx_calc_map_label(view_1, view_2, label_test):
    dist = scipy.spatial.distance.cdist(view_1, view_2, 'cosine')
    return calc_map_from_dist(dist, label_test)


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

    inst_criterion = CrossModalLoss(temp=0.1).cuda()
    intra_criterion = SupConLoss(temperature=0.1).cuda()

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
