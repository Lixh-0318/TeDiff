"""Evaluation-only entry point for TeDiff.

The training scripts evaluate on the unseen test split during training and keep
the epoch with the best *test* score.  This script evaluates an already trained
checkpoint (``best-img_net.pth`` / ``best-pt_net.pth``) without retraining, so
that the reported numbers can be reproduced and so that a new embedding can be
compared under exactly the same protocol.

Examples
--------
# OS-MN40-CMR, same protocol as ``train.sh``
python eval.py --benchmark mn40 --dataset_dir /home/data/openset-data/OS-MN40-CMR \
    --ckpt_dir ./checkpoints_final_v4/mn40_b16_full

# inductive ablation (GND + CMQR disabled -> Table 3 row "w/o GND, CMQR")
python eval.py --benchmark mn40 --dataset_dir /home/data/openset-data/OS-MN40-CMR \
    --ckpt_dir ./checkpoints_final_v4/mn40_b16_full \
    --diffusion_k 0 --cross_diffusion_k 0

# HGM2R-comparable metric suite
python eval.py --benchmark mn40 ... --metrics map,recall@100,ndcg@100,anmrr
"""

import argparse
import json
import os
import random

import numpy as np
import torch

from models.image_encoder import Img_encoder
from models.pt_encoder import Pt_encoder
from tools.dataset import ModelNet_Dataset, collate_fn
from tools.feature_config import resolve_feature_dims
from tools.metrics import parse_metrics, summarize
from tools.retrieval import collect_eval_features, te_diff_distance_matrices


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained TeDiff checkpoint")

    parser.add_argument("--benchmark", type=str, default="mn40",
                        choices=["mn40", "mn10", "abo"])

    # --- data ---------------------------------------------------------------
    parser.add_argument("--dataset_dir", type=str,
                        default="/home/data/openset-data/OS-MN40-CMR",
                        help="MN40: root containing splits/ and features/")
    parser.add_argument("--h5_dir", type=str,
                        default="/home/data/openset-data/OS-MN10-CMR",
                        help="MN10: root containing splits/ (and h5 files)")
    parser.add_argument("--dataset_root", type=str,
                        default="/home/data/openset-data/OS-ABO-CMR",
                        help="ABO: root containing metadata and raw/")
    parser.add_argument("--metadata", type=str,
                        default="/home/data/openset-data/OS-ABO-CMR/abo_data_with_category.json")
    parser.add_argument("--h5_train", type=str,
                        default="/home/data/openset-data/OS-ABO-CMR/raw/points/abo_train.h5")
    parser.add_argument("--h5_test", type=str,
                        default="/home/data/openset-data/OS-ABO-CMR/raw/points/abo_test.h5")
    parser.add_argument("--partition_mode", type=str, default="core_pool",
                        choices=["h5", "core_pool"])

    # --- features -----------------------------------------------------------
    parser.add_argument("--feat_backbone", type=str, default="b16",
                        choices=["b16", "bigG14"])
    parser.add_argument("--img_feat_name", type=str, default=None)
    parser.add_argument("--pc_feat_name", type=str, default=None)
    parser.add_argument("--depth_feat_name", type=str, default=None)
    parser.add_argument("--img_pre_extracted_dim", type=int, default=None)
    parser.add_argument("--pc_pre_extracted_dim", type=int, default=None)
    parser.add_argument("--depth_pre_extracted_dim", type=int, default=None)
    parser.add_argument("--mv_feat", type=str, default=None)
    parser.add_argument("--mv_feat_test", type=str, default=None)
    parser.add_argument("--depth_feat", type=str, default=None)
    parser.add_argument("--depth_feat_test", type=str, default=None)
    parser.add_argument("--pc_train_feat", type=str, default=None)
    parser.add_argument("--pc_test_feat", type=str, default=None)
    parser.add_argument("--train_img_views", type=int, default=2)
    parser.add_argument("--eval_img_views", type=int, default=2)

    # --- checkpoint ---------------------------------------------------------
    parser.add_argument("--ckpt_dir", type=str, default=None,
                        help="directory holding best-img_net.pth / best-pt_net.pth")
    parser.add_argument("--img_ckpt", type=str, default=None)
    parser.add_argument("--pt_ckpt", type=str, default=None)

    # --- test-time modules (same defaults as the paper) ---------------------
    parser.add_argument("--late_alpha", type=float, default=0.5,
                        help="PC weight for late feature fusion; depth weight is 1-alpha.")
    parser.add_argument("--diffusion_k", type=int, default=25)
    parser.add_argument("--diffusion_lambda", type=float, default=1.0)
    parser.add_argument("--diffusion_tau", type=float, default=0.1)
    parser.add_argument("--diffusion_steps", type=int, default=5)
    parser.add_argument("--cross_diffusion_k", type=int, default=25)
    parser.add_argument("--cross_diffusion_beta", type=float, default=1.0)

    # --- runtime ------------------------------------------------------------
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default=None,
                        help="e.g. cuda:0 or cpu; defaults to cuda when available")
    parser.add_argument("--metrics", type=str, default="map",
                        help="comma separated: map,map_interp,recall@100,ndcg@100,anmrr")
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--json", type=str, default=None,
                        help="optional path to dump the metrics as JSON")
    return parser.parse_args()


def build_eval_set(args):
    """Return (dataset, collate_fn) for the unseen test split of the benchmark."""
    if args.benchmark == "mn40":
        resolve_feature_dims(args)
        dataset = ModelNet_Dataset(
            dataset_dir=args.dataset_dir,
            partition="test",
            img_feat_name=args.img_feat_name,
            pc_feat_name=args.pc_feat_name,
            depth_feat_name=args.depth_feat_name,
        )
        return dataset, collate_fn

    if args.benchmark == "mn10":
        from tools.modelnet10_dataset import (
            MODELNET10_SEEN_CLASSES,
            MODELNET10_UNSEEN_CLASSES,
            ModelNet10FeatureDataset,
            modelnet10_collate_fn,
        )
        from train_modelnet10 import configure_modelnet10

        configure_modelnet10(args)
        dataset = ModelNet10FeatureDataset(
            h5_dir=args.h5_dir,
            mv_feat_path=args.mv_feat,
            mv_feat_test_path=args.mv_feat_test,
            depth_feat_path=args.depth_feat,
            depth_feat_test_path=args.depth_feat_test,
            pc_train_feat_path=args.pc_train_feat,
            pc_test_feat_path=args.pc_test_feat,
            partition="test",
            seen_classes=MODELNET10_SEEN_CLASSES,
            unseen_classes=MODELNET10_UNSEEN_CLASSES,
            train_img_views=args.train_img_views,
            eval_img_views=args.eval_img_views,
        )
        return dataset, modelnet10_collate_fn

    from tools.abo_dataset import (
        ABO_CORE_SEEN_CLASSES,
        ABO_CORE_UNSEEN_CLASSES,
        ABOFeatureDataset,
        abo_collate_fn,
    )
    from train_abo import configure_abo

    configure_abo(args)
    dataset = ABOFeatureDataset(
        metadata_path=args.metadata,
        mv_feat_path=args.mv_feat,
        depth_feat_path=args.depth_feat,
        pc_train_feat_path=args.pc_train_feat,
        pc_test_feat_path=args.pc_test_feat,
        h5_train_path=args.h5_train,
        h5_test_path=args.h5_test,
        partition="test",
        seen_classes=ABO_CORE_SEEN_CLASSES,
        unseen_classes=ABO_CORE_UNSEEN_CLASSES,
        mv_feat_test_path=args.mv_feat_test,
        depth_feat_test_path=args.depth_feat_test,
        train_img_views=args.train_img_views,
        eval_img_views=args.eval_img_views,
        partition_mode=args.partition_mode,
    )
    return dataset, abo_collate_fn


def resolve_checkpoints(args):
    img_ckpt = args.img_ckpt
    pt_ckpt = args.pt_ckpt
    if args.ckpt_dir:
        img_ckpt = img_ckpt or os.path.join(args.ckpt_dir, "best-img_net.pth")
        pt_ckpt = pt_ckpt or os.path.join(args.ckpt_dir, "best-pt_net.pth")
    if not img_ckpt or not pt_ckpt:
        raise SystemExit("Pass --ckpt_dir DIR or both --img_ckpt and --pt_ckpt")
    for path in (img_ckpt, pt_ckpt):
        if not os.path.isfile(path):
            raise SystemExit("Checkpoint not found: %s" % path)
    return img_ckpt, pt_ckpt


def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    img_ckpt, pt_ckpt = resolve_checkpoints(args)
    dataset, collate = build_eval_set(args)

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.eval_batch_size, shuffle=False,
        num_workers=0, collate_fn=collate,
    )

    img_net = Img_encoder(input_dim=args.img_pre_extracted_dim).to(device)
    pt_net = Pt_encoder(pc_dim=args.pc_pre_extracted_dim,
                        depth_dim=args.depth_pre_extracted_dim).to(device)
    img_net.load_state_dict(torch.load(img_ckpt, map_location="cpu", weights_only=True))
    pt_net.load_state_dict(torch.load(pt_ckpt, map_location="cpu", weights_only=True))
    img_net.eval()
    pt_net.eval()

    metric_names = parse_metrics(args.metrics)
    print(">>> [EVAL] benchmark=%s | backbone=%s | device=%s | samples=%d" %
          (args.benchmark, args.feat_backbone, device, len(dataset)))
    print("    GND: k=%d lambda=%.2f tau=%.2f steps=%d | CMQR: k=%d beta=%.2f | "
          "fusion alpha=%.2f" %
          (args.diffusion_k, args.diffusion_lambda, args.diffusion_tau,
           args.diffusion_steps, args.cross_diffusion_k,
           args.cross_diffusion_beta, args.late_alpha))

    img_feat, pt_feat, label = collect_eval_features(img_net, pt_net, loader, device=device)
    i2p_distance, p2i_distance = te_diff_distance_matrices(
        img_feat, pt_feat[0], pt_feat[1],
        late_alpha=args.late_alpha,
        diffusion_k=args.diffusion_k,
        diffusion_lambda=args.diffusion_lambda,
        diffusion_tau=args.diffusion_tau,
        diffusion_steps=args.diffusion_steps,
        cross_k=args.cross_diffusion_k,
        cross_beta=args.cross_diffusion_beta,
    )

    i2p = summarize(i2p_distance, label, metric_names)
    p2i = summarize(p2i_distance, label, metric_names)

    print("-" * 56)
    print("  %-12s %10s %10s %10s" % ("metric", "I2P", "P2I", "Mean"))
    for name in metric_names:
        mean = (i2p[name] + p2i[name]) / 2.0
        print("  %-12s %10.2f %10.2f %10.2f" % (name, i2p[name], p2i[name], mean))
    print("-" * 56)

    if args.json:
        payload = {
            "benchmark": args.benchmark,
            "backbone": args.feat_backbone,
            "metrics": {name: {"i2p": i2p[name], "p2i": p2i[name],
                               "mean": (i2p[name] + p2i[name]) / 2.0}
                        for name in metric_names},
            "config": {
                "late_alpha": args.late_alpha,
                "diffusion_k": args.diffusion_k,
                "diffusion_lambda": args.diffusion_lambda,
                "diffusion_tau": args.diffusion_tau,
                "diffusion_steps": args.diffusion_steps,
                "cross_diffusion_k": args.cross_diffusion_k,
                "cross_diffusion_beta": args.cross_diffusion_beta,
                "seed": args.seed,
            },
        }
        with open(args.json, "w") as handle:
            json.dump(payload, handle, indent=2)
        print("metrics written to %s" % args.json)


if __name__ == "__main__":
    main()
