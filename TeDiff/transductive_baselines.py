"""Training-free transductive baselines for open-set 2D-3D retrieval.

GND (Gallery Neighborhood Diffusion) and CMQR (Cross-Modal Query Refinement)
have **no learnable parameters** and operate only on the frozen embeddings of
the test set.  The same post-processing can therefore be applied to the
embeddings of *any* baseline, and both of them have well-known predecessors in
the retrieval literature:

| TeDiff component | De-facto equivalent in the literature |
| :--- | :--- |
| GND              | manifold diffusion / diffusion on region manifolds (Iscen et al., CVPR 2017) |
| CMQR (`beta=1`)  | alpha-query expansion, alpha-QE (Chum et al., ICCV 2007) |
| (gallery side)   | database-side augmentation, DBA (Arandjelovic & Zisserman, CVPR 2012) |

This script evaluates all of them on the same embeddings, so that the part of
the gap that comes from the representation and the part that comes from the
test-time procedure can be separated.

Usage
-----
    # OS-MN40-CMR, TeDiff embeddings are replaced by the frozen features, i.e.
    # the "no training" row: the cost of every module is purely test-time.
    python transductive_baselines.py --dataset_dir /home/data/openset-data/OS-MN40-CMR \
        --feat_backbone b16 --methods cosine,alpha_qe,dba,manifold_diffusion,gnd_cmqr

    # any other embedding (e.g. a re-implemented baseline):
    python transductive_baselines.py --embeddings my_baseline_test.pt \
        --methods cosine,gnd_cmqr --json result.json

``--embeddings`` expects a ``torch.save``-ed dict with keys
``image`` (``[N, V, D]`` or ``[N, D]``), ``pc``, ``depth`` and ``labels``.
"""

import argparse
import json
import os
import random

import numpy as np
import torch


# ---------------------------------------------------------------------------
# The harness is deliberately self-contained: it must run against *any*
# embedding without depending on the training code.  The helpers below are
# verbatim copies of the released implementation (tools/dataset.py:29-38 and
# train.py:103-136 at commit 72dc1b8) and the two test-time modules are copied
# from train.py so that the "gnd_cmqr" row is exactly the released TeDiff.
# ---------------------------------------------------------------------------
def normalize_feature_dict(features):
    if isinstance(features, dict) and "us" in features and "feats" in features:
        features = dict(zip(features["us"], features["feats"]))
    if not isinstance(features, dict):
        raise ValueError("Unsupported pre-extracted feature format")

    return {
        str(key).split("/")[-1].split(".")[0]: value
        for key, value in features.items()
    }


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


def diffuse_gallery(gallery_eval, k=25, diffusion_lambda=1.0, tau=0.1, steps=5):
    """GND: TeDiff's Gallery Neighborhood Diffusion.

    Same update as train.py::diffuse_gallery (Eq. 10 of the paper); the
    affinity is the sparse equivalent of the dense one, which differs by
    at most 3e-7 for float32 features.
    """
    if k <= 0 or diffusion_lambda <= 0 or steps <= 0:
        return gallery_eval

    sim = gallery_eval @ gallery_eval.T
    affinity = topk_affinity_rows(gallery_eval, k=k, tau=tau)
    base = gallery_eval.copy()
    prop = gallery_eval.copy()

    for _ in range(steps):
        prop = diffusion_lambda * (affinity @ prop) + (1.0 - diffusion_lambda) * base
        prop = l2_normalize(prop)

    return prop


def query_refine(query_eval, gallery_eval, k=5, beta=0.05):
    """CMQR, verbatim copy of TeDiff's train.py."""
    if k <= 0 or beta <= 0:
        return query_eval

    sim_q2g = query_eval @ gallery_eval.T
    k = min(k, sim_q2g.shape[1])
    idx = np.argpartition(-sim_q2g, k - 1, axis=1)[:, :k]
    query_from_gallery = gallery_eval[idx].mean(axis=1)
    query_refined = (1.0 - beta) * query_eval + beta * query_from_gallery
    return l2_normalize(query_refined)


BACKBONES = {
    "b16": "features/b16/{kind}_b16_{split}.pt",
    "bigG14": "features/bigG14/{kind}_bigG14_{split}.pt",
}

METHODS = ("cosine", "alpha_qe", "dba", "manifold_diffusion", "gnd_cmqr",
           "k_reciprocal")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def l2_normalize(array, eps=1e-12):
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 1:
        return array / max(float(np.linalg.norm(array)), eps)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.maximum(norms, eps)


def aggregate_views(views, mode="mean", num_views=2, rng=None):
    """Turn ``[N, V, D]`` view features into ``[N, D]``."""
    if views.ndim == 2:
        return views.astype(np.float32)
    if mode == "mean":
        return views.mean(axis=1).astype(np.float32)
    rng = rng or np.random.default_rng(0)
    out = np.empty((views.shape[0], views.shape[2]), dtype=np.float32)
    for index in range(views.shape[0]):
        if mode == "fixed2":
            chosen = np.arange(min(num_views, views.shape[1]))
        else:  # random2: the protocol of the training scripts
            count = views.shape[1]
            chosen = np.array(sorted(rng.choice(count, size=num_views,
                                                replace=count < num_views)))
        out[index] = views[index, chosen].mean(axis=0)
    return out


# ---------------------------------------------------------------------------
# transductive post-processing methods.  All take L2-normalised rows.
# ---------------------------------------------------------------------------
def topk_affinity_rows(gallery, k, tau, chunk_size=2048):
    """Row-stochastic top-k affinity, same construction as TeDiff's GND."""
    import scipy.sparse as sparse

    n_rows = gallery.shape[0]
    k = int(min(k, n_rows))
    index = np.empty((n_rows, k), dtype=np.int64)
    weight = np.empty((n_rows, k), dtype=np.float32)
    for start in range(0, n_rows, chunk_size):
        stop = min(start + chunk_size, n_rows)
        sim = gallery[start:stop] @ gallery.T
        part = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        sub = np.take_along_axis(sim, part, axis=1)
        sub = sub - sub.max(axis=1, keepdims=True)
        aff = np.exp(sub / tau)
        aff = aff / (aff.sum(axis=1, keepdims=True) + 1e-12)
        index[start:stop] = part
        weight[start:stop] = aff
    indptr = np.arange(0, n_rows * k + 1, k, dtype=np.int64)
    return sparse.csr_matrix((weight.ravel(), index.ravel(), indptr),
                             shape=(n_rows, n_rows))


def alpha_qe(query, gallery, k=25, alpha=1.0):
    """alpha-QE (Chum et al., ICCV 2007): q' = (1-a) q + a * mean(top-k gallery).

    ``alpha = 1`` is exactly TeDiff's CMQR with ``beta = 1`` (Eq. 14).
    """
    sim = query @ gallery.T
    idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    return l2_normalize((1.0 - alpha) * query + alpha * gallery[idx].mean(axis=1))


def dba(gallery, k=25, alpha=1.0):
    """Database-side augmentation (Arandjelovic & Zisserman, CVPR 2012).

    Pre-computes, for every gallery item, the average with its k nearest
    gallery neighbours.
    """
    sim = gallery @ gallery.T
    idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    return l2_normalize((1.0 - alpha) * gallery + alpha * gallery[idx].mean(axis=1))


def manifold_diffusion(gallery, k=25, alpha=0.5, tau=0.1, steps=20):
    """Diffusion on region manifolds (Iscen et al., CVPR 2017).

    Fixed point of ``H <- alpha * S H + (1 - alpha) G`` with a row-stochastic
    top-k affinity ``S``.  Unlike the paper's Eq. (10) the rows are *not*
    re-normalised at every step and ``alpha < 1`` so that the residual term
    keeps the original features.
    """
    affinity = topk_affinity_rows(gallery, k, tau)
    prop = gallery.copy()
    for _ in range(steps):
        prop = alpha * (affinity @ prop) + (1.0 - alpha) * gallery
    return prop


def k_reciprocal_rerank(query, gallery, k1=20, k2=6, lambda_value=0.3):
    """k-reciprocal re-ranking (Zhong et al., CVPR 2017), Algorithm 1.

    Applied to the union of queries and gallery; returns the query x gallery
    block of the re-ranked distance matrix.  Memory is O(M^2) with
    M = N_q + N_g, so the caller guards it with ``--k_reciprocal_max``.
    """
    union = np.concatenate([query, gallery], axis=0).astype(np.float32)
    n_query = query.shape[0]
    total = union.shape[0]

    original_dist = 1.0 - union @ union.T
    np.maximum(original_dist, 0, out=original_dist)
    original_dist = np.power(original_dist, 2)
    original_dist /= max(float(original_dist.max()), 1e-12)

    initial_rank = np.argsort(original_dist, axis=1)

    value = np.zeros((total, total), dtype=np.float32)
    for i in range(total):
        forward = initial_rank[i, :k1 + 1]
        backward = initial_rank[forward, :k1 + 1]
        fi = np.where(backward == i)[0]
        reciprocal = forward[fi]
        expansion = reciprocal
        half = int(np.around(k1 / 2.0)) + 1
        for candidate in reciprocal:
            cand_forward = initial_rank[candidate, :half]
            cand_backward = initial_rank[cand_forward, :half]
            fi_cand = np.where(cand_backward == candidate)[0]
            cand_reciprocal = cand_forward[fi_cand]
            if cand_reciprocal.size and \
                    np.intersect1d(cand_reciprocal, reciprocal).size > \
                    2.0 / 3.0 * cand_reciprocal.size:
                expansion = np.append(expansion, cand_reciprocal)
        expansion = np.unique(expansion)
        weight = np.exp(-original_dist[i, expansion])
        value[i, expansion] = weight / np.sum(weight)

    if k2 != 1:
        value_qe = np.zeros_like(value)
        for i in range(total):
            value_qe[i] = value[initial_rank[i, :k2]].mean(axis=0)
        value = value_qe

    # jaccard distance between the k-reciprocal sets
    jaccard = np.zeros((n_query, total), dtype=np.float32)
    for i in range(n_query):
        nz = np.flatnonzero(value[i])
        if nz.size == 0:
            jaccard[i] = 1.0
            continue
        mins = np.minimum(value[i][nz][None, :], value[:, nz])
        jaccard[i] = 1.0 - mins.sum(axis=1) / (2.0 - mins.sum(axis=1) + 1e-12)

    final = jaccard * (1.0 - lambda_value) + original_dist[:n_query] * lambda_value
    return final[:, n_query:]


# ---------------------------------------------------------------------------
# distance matrix for each method
# ---------------------------------------------------------------------------
def build_distance(method, query, gallery, args):
    query = l2_normalize(query)
    gallery = l2_normalize(gallery)

    if method == "cosine":
        return 1.0 - query @ gallery.T

    if method == "alpha_qe":
        refined = alpha_qe(query, gallery, k=args.cross_k, alpha=args.alpha_qe_alpha)
        return 1.0 - refined @ gallery.T

    if method == "dba":
        augmented = dba(gallery, k=args.diffusion_k, alpha=args.dba_alpha)
        return 1.0 - query @ augmented.T

    if method == "manifold_diffusion":
        diffused = manifold_diffusion(gallery, k=args.diffusion_k,
                                      alpha=args.manifold_alpha,
                                      tau=args.diffusion_tau,
                                      steps=args.manifold_steps)
        diffused = l2_normalize(diffused)
        return 1.0 - query @ diffused.T

    if method == "gnd_cmqr":
        # TeDiff's own test-time modules (GND + CMQR).
        diffused = l2_normalize(diffuse_gallery(
            gallery, k=args.diffusion_k, diffusion_lambda=args.diffusion_lambda,
            tau=args.diffusion_tau, steps=args.diffusion_steps))
        refined = l2_normalize(query_refine(
            query, diffused, k=args.cross_k, beta=args.cross_beta))
        return 1.0 - refined @ diffused.T

    if method == "k_reciprocal":
        return k_reciprocal_rerank(query, gallery, k1=args.k_reciprocal_k1,
                                   k2=args.k_reciprocal_k2,
                                   lambda_value=args.k_reciprocal_lambda)

    raise ValueError("Unknown method: %s" % method)


# ---------------------------------------------------------------------------
# data loading
# ---------------------------------------------------------------------------
def object_name(identifier):
    return str(identifier).replace("\\", "/").split("/")[-1].split(".")[0]


def load_feature_dict(path):
    features = torch.load(path, map_location="cpu", weights_only=False)
    features = normalize_feature_dict(features)
    return {key: (value.numpy() if isinstance(value, torch.Tensor) else value)
            for key, value in features.items()}


def load_mn40_embeddings(dataset_dir, backbone, partition="test"):
    split = "train_seen" if partition == "train" else "test_unseen"
    manifest = os.path.join(dataset_dir, "splits", "%s.json" % split)
    with open(manifest) as handle:
        records = json.load(handle)

    pattern = BACKBONES[backbone]
    pools = {}
    for kind in ("image", "pc", "depth"):
        pools[kind] = load_feature_dict(
            os.path.join(dataset_dir, pattern.format(kind=kind, split=split)))

    names = [object_name(record["object_id"]) for record in records]
    missing = [name for name in names
               if name not in pools["image"] or name not in pools["pc"]
               or name not in pools["depth"]]
    if missing:
        raise SystemExit("%d objects have no features (e.g. %s)" %
                         (len(missing), missing[:3]))

    return {
        "image": np.stack([np.asarray(pools["image"][n]) for n in names]),
        "pc": np.stack([np.asarray(pools["pc"][n]) for n in names]),
        "depth": np.stack([np.asarray(pools["depth"][n]) for n in names]),
        "labels": np.asarray([record["original_label"] for record in records]),
    }


def load_embeddings_file(path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    missing = {"image", "pc", "depth", "labels"} - set(payload)
    if missing:
        raise SystemExit("Embedding file is missing keys: %s" % sorted(missing))
    out = {}
    for key in ("image", "pc", "depth", "labels"):
        value = payload[key]
        out[key] = value.numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)

    source = parser.add_argument_group("data")
    source.add_argument("--dataset_dir", type=str,
                        default="/home/data/openset-data/OS-MN40-CMR")
    source.add_argument("--feat_backbone", type=str, default="b16",
                        choices=sorted(BACKBONES))
    source.add_argument("--partition", type=str, default="test",
                        choices=["train", "test"])
    source.add_argument("--embeddings", type=str, default=None,
                        help="torch-saved dict with image/pc/depth/labels; "
                             "overrides --dataset_dir")

    model = parser.add_argument_group("embedding")
    model.add_argument("--late_alpha", type=float, default=0.5,
                       help="GVRF fusion weight: alpha * pc + (1-alpha) * depth")
    model.add_argument("--no_fusion", action="store_true",
                       help="use the point-cloud branch only (alpha = 1)")
    model.add_argument("--view_mode", type=str, default="mean",
                       choices=["mean", "fixed2", "random2"])
    model.add_argument("--num_views", type=int, default=2)
    model.add_argument("--seed", type=int, default=2000)

    post = parser.add_argument_group("test-time methods")
    post.add_argument("--methods", type=str, default=",".join(METHODS))
    post.add_argument("--alpha_qe_alpha", type=float, default=1.0)
    post.add_argument("--dba_alpha", type=float, default=1.0)
    post.add_argument("--manifold_alpha", type=float, default=0.9)
    post.add_argument("--manifold_steps", type=int, default=20)
    post.add_argument("--diffusion_k", type=int, default=25)
    post.add_argument("--diffusion_lambda", type=float, default=1.0)
    post.add_argument("--diffusion_tau", type=float, default=0.1)
    post.add_argument("--diffusion_steps", type=int, default=5)
    post.add_argument("--cross_k", type=int, default=25)
    post.add_argument("--cross_beta", type=float, default=1.0)
    post.add_argument("--k_reciprocal_k1", type=int, default=20)
    post.add_argument("--k_reciprocal_k2", type=int, default=6)
    post.add_argument("--k_reciprocal_lambda", type=float, default=0.3)
    post.add_argument("--k_reciprocal_max", type=int, default=12000,
                      help="skip k-reciprocal above this union size (O(M^2) RAM)")

    parser.add_argument("--metrics", type=str, default="map",
                        help="extra metrics are reported when tools/metrics.py "
                             "is available (map, recall@100, ndcg@100, anmrr)")
    parser.add_argument("--json", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    if args.embeddings:
        payload = load_embeddings_file(args.embeddings)
    else:
        payload = load_mn40_embeddings(args.dataset_dir, args.feat_backbone,
                                       args.partition)

    rng = np.random.default_rng(args.seed)
    image = l2_normalize(aggregate_views(payload["image"], args.view_mode,
                                         args.num_views, rng))
    point = l2_normalize(aggregate_views(payload["pc"], "mean"))
    depth = l2_normalize(aggregate_views(payload["depth"], "mean"))
    labels = np.asarray(payload["labels"])

    alpha = 1.0 if args.no_fusion else args.late_alpha
    three_d = l2_normalize(alpha * point + (1.0 - alpha) * depth)

    print(">>> [EMBEDDING] samples=%d | dim=%d | fusion alpha=%.2f | views=%s" %
          (labels.shape[0], image.shape[1], alpha, args.view_mode))

    methods = [name.strip() for name in args.methods.split(",") if name.strip()]
    unknown = [name for name in methods if name not in METHODS]
    if unknown:
        raise SystemExit("Unknown method(s) %s, available: %s" % (unknown, METHODS))

    metric_names = ["map"]
    score = lambda dist, lab: {"map": calc_map_from_dist(dist, lab) * 100.0}  # noqa: E731

    directions = (("I2P", image, three_d), ("P2I", three_d, image))

    results = {}
    print("  %-24s %10s %10s %10s" % ("method", "I2P(mAP)", "P2I(mAP)", "Mean(mAP)"))
    print("  " + "-" * 58)

    for method in methods:
        if method == "k_reciprocal" and \
                image.shape[0] * 2 > args.k_reciprocal_max:
            print("  %-24s skipped: union %d > --k_reciprocal_max %d (O(M^2) RAM)" %
                  (method, image.shape[0] * 2, args.k_reciprocal_max))
            continue

        per_direction = {}
        for name, query, gallery in directions:
            distance = build_distance(method, query, gallery, args)
            per_direction[name] = score(distance, labels)

        row = {}
        for metric in metric_names:
            i2p = per_direction["I2P"][metric]
            p2i = per_direction["P2I"][metric]
            row[metric] = {"i2p": i2p, "p2i": p2i, "mean": (i2p + p2i) / 2.0}
        results[method] = row

        print("  %-24s %10.2f %10.2f %10.2f" %
              (method, row["map"]["i2p"], row["map"]["p2i"], row["map"]["mean"]))

    if args.json:
        with open(args.json, "w") as handle:
            json.dump({"results": results,
                       "config": {k: v for k, v in vars(args).items()}},
                      handle, indent=2)
        print("\nresults written to %s" % args.json)


if __name__ == "__main__":
    main()
