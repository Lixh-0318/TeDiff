import argparse
import os
import random
import warnings

import numpy as np
import torch
import torch.optim as optim

from models.image_encoder import Img_encoder
from models.pt_encoder import Pt_encoder
from tools.modelnet10_dataset import (
    MODELNET10_SEEN_CLASSES,
    MODELNET10_UNSEEN_CLASSES,
    ModelNet10FeatureDataset,
    modelnet10_collate_fn,
)
from train import build_criteria, test, train_epoch


warnings.filterwarnings("ignore", category=FutureWarning)


def build_modelnet10_split(args):
    seen_classes = MODELNET10_SEEN_CLASSES
    unseen_classes = MODELNET10_UNSEEN_CLASSES
    split_name = "mn10_core_2_seen_8_unseen"

    print(">>> [MN10 SPLIT] %s | seen=%d | unseen=%d" %
          (split_name, len(seen_classes), len(unseen_classes)))

    os.makedirs(args.save, exist_ok=True)
    split_path = os.path.join(args.save, "openset_split.txt")
    with open(split_path, "w") as f:
        f.write("split=%s\n" % split_name)
        f.write("seen=%s\n" % ",".join(map(str, seen_classes)))
        f.write("unseen=%s\n" % ",".join(map(str, unseen_classes)))

    return seen_classes, unseen_classes


def configure_modelnet10(args):
    configs = {
        "b16": {
            "dim": 512,
            "mv_feat": "/home/data/openset-data/OS-MN10-CMR/features/b16/image_b16_train_seen.pt",
            "mv_feat_test": "/home/data/openset-data/OS-MN10-CMR/features/b16/image_b16_test_unseen.pt",
            "depth_feat": "/home/data/openset-data/OS-MN10-CMR/features/b16/depth_b16_train_seen.pt",
            "depth_feat_test": "/home/data/openset-data/OS-MN10-CMR/features/b16/depth_b16_test_unseen.pt",
            "pc_train_feat": "/home/data/openset-data/OS-MN10-CMR/features/b16/pc_b16_train_seen.pt",
            "pc_test_feat": "/home/data/openset-data/OS-MN10-CMR/features/b16/pc_b16_test_unseen.pt",
        },
        "bigG14": {
            "dim": 1280,
            "mv_feat": "/home/data/openset-data/OS-MN10-CMR/features/bigG14/image_bigG14_train_seen.pt",
            "mv_feat_test": "/home/data/openset-data/OS-MN10-CMR/features/bigG14/image_bigG14_test_unseen.pt",
            "depth_feat": "/home/data/openset-data/OS-MN10-CMR/features/bigG14/depth_bigG14_train_seen.pt",
            "depth_feat_test": "/home/data/openset-data/OS-MN10-CMR/features/bigG14/depth_bigG14_test_unseen.pt",
            "pc_train_feat": "/home/data/openset-data/OS-MN10-CMR/features/bigG14/pc_bigG14_train_seen.pt",
            "pc_test_feat": "/home/data/openset-data/OS-MN10-CMR/features/bigG14/pc_bigG14_test_unseen.pt",
        },
    }
    config = configs[args.feat_backbone]
    args.img_pre_extracted_dim = config["dim"]
    args.pc_pre_extracted_dim = config["dim"]
    args.depth_pre_extracted_dim = config["dim"]
    for name in [
        "mv_feat", "mv_feat_test", "depth_feat", "depth_feat_test",
        "pc_train_feat", "pc_test_feat",
    ]:
        if getattr(args, name) is None:
            setattr(args, name, config[name])


def training(args):
    os.makedirs(args.save, exist_ok=True)
    configure_modelnet10(args)
    seen_classes, unseen_classes = build_modelnet10_split(args)

    print(">>> [MN10 CONFIG] backbone=%s | point_features=PC+Depth" %
          args.feat_backbone)

    if torch.cuda.is_available():
        torch.cuda.init()

    img_net = Img_encoder(
        input_dim=args.img_pre_extracted_dim,
    ).cuda()
    pt_net = Pt_encoder(
        pc_dim=args.pc_pre_extracted_dim,
        depth_dim=args.depth_pre_extracted_dim,
    ).cuda()

    inst_criterion, intra_criterion = build_criteria(args)

    optimizer_img = optim.Adam(
        img_net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    optimizer_pt = optim.Adam(
        pt_net.parameters(), lr=args.lr_pt, weight_decay=args.weight_decay)

    train_set = ModelNet10FeatureDataset(
        h5_dir=args.h5_dir,
        mv_feat_path=args.mv_feat,
        mv_feat_test_path=args.mv_feat_test,
        depth_feat_path=args.depth_feat,
        depth_feat_test_path=args.depth_feat_test,
        pc_train_feat_path=args.pc_train_feat,
        pc_test_feat_path=args.pc_test_feat,
        partition="train",
        seen_classes=seen_classes,
        unseen_classes=unseen_classes,
        train_img_views=args.train_img_views,
        eval_img_views=args.eval_img_views,
    )
    eval_set = ModelNet10FeatureDataset(
        h5_dir=args.h5_dir,
        mv_feat_path=args.mv_feat,
        mv_feat_test_path=args.mv_feat_test,
        depth_feat_path=args.depth_feat,
        depth_feat_test_path=args.depth_feat_test,
        pc_train_feat_path=args.pc_train_feat,
        pc_test_feat_path=args.pc_test_feat,
        partition="test",
        seen_classes=seen_classes,
        unseen_classes=unseen_classes,
        train_img_views=args.train_img_views,
        eval_img_views=args.eval_img_views,
    )

    data_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=modelnet10_collate_fn,
    )
    eval_data_loader = torch.utils.data.DataLoader(
        eval_set,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=modelnet10_collate_fn,
    )

    print("Train batches: %d, Test batches: %d" %
          (len(data_loader), len(eval_data_loader)))

    best = {"i2p": 0.0, "p2i": 0.0, "mean": 0.0, "epoch": 0}
    for epoch in range(args.epochs):
        if epoch > 0 and epoch % args.lr_step == 0:
            for opt in [optimizer_img, optimizer_pt]:
                for param_group in opt.param_groups:
                    param_group["lr"] *= 0.1

        train_epoch(
            args, epoch, img_net, pt_net, data_loader,
            optimizer_img, optimizer_pt,
            inst_criterion, intra_criterion,
        )

        if epoch % args.eval_interval == 0:
            i2p, p2i = test(args, epoch, img_net, pt_net, eval_data_loader)
            mean = (i2p + p2i) / 2.0
            if mean > best["mean"]:
                best = {"i2p": i2p, "p2i": p2i, "mean": mean, "epoch": epoch}
                torch.save(img_net.state_dict(),
                           os.path.join(args.save, "best-img_net.pth"))
                torch.save(pt_net.state_dict(),
                           os.path.join(args.save, "best-pt_net.pth"))

    print("\n" + "*" * 40)
    print("           MN10 TRAINING FINISHED")
    print("-" * 40)
    print("BEST TeDiff MN10 (Epoch %d): I2P: %.2f | P2I: %.2f | Mean: %.2f" %
          (best["epoch"], best["i2p"], best["p2i"], best["mean"]))
    print("*" * 40 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train TeDiff on OS-MN10-CMR")
    parser.add_argument("--h5_dir", type=str,
                        default="/home/data/openset-data/OS-MN10-CMR")
    parser.add_argument("--mv_feat", type=str, default=None)
    parser.add_argument("--mv_feat_test", type=str, default=None)
    parser.add_argument("--depth_feat", type=str, default=None)
    parser.add_argument("--depth_feat_test", type=str, default=None)
    parser.add_argument("--pc_train_feat", type=str, default=None)
    parser.add_argument("--pc_test_feat", type=str, default=None)
    parser.add_argument("--save", type=str,
                        default="./checkpoints_final_v4/mn10_b16_full")

    parser.add_argument("--feat_backbone", type=str, default="b16",
                        choices=["b16", "bigG14"])
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--eval_interval", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--lr_pt", type=float, default=0.001)
    parser.add_argument("--lr_step", type=int, default=100)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--w_inst_c", type=float, default=1.5)
    parser.add_argument("--w_intra", type=float, default=1.0)
    parser.add_argument("--lambda_cross", type=float, default=None,
                        help="paper Eq. (5) weight: L = L_intra + lambda * L_cross. "
                             "When given it overrides --w_inst_c/--w_intra and also "
                             "switches to the Eq. (1)-(4) loss definitions and "
                             "denominators; leave it unset to reproduce the released runs.")
    parser.add_argument("--per_print", type=int, default=20)
    parser.add_argument("--train_img_views", type=int, default=2)
    parser.add_argument("--eval_img_views", type=int, default=2)
    parser.add_argument("--late_alpha", type=float, default=0.5,
                        help="PC weight for late feature fusion; depth weight is 1-alpha.")
    parser.add_argument("--diffusion_k", type=int, default=25)
    parser.add_argument("--diffusion_lambda", type=float, default=1.0)
    parser.add_argument("--diffusion_tau", type=float, default=0.1)
    parser.add_argument("--diffusion_steps", type=int, default=5)
    parser.add_argument("--cross_diffusion_k", type=int, default=25)
    parser.add_argument("--cross_diffusion_beta", type=float, default=1.0)
    args = parser.parse_args()

    random.seed(2000)
    np.random.seed(2000)
    torch.manual_seed(2000)
    training(args)
