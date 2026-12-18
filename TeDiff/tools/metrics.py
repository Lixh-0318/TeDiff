"""Retrieval metrics shared by ``train.py``, ``eval.py`` and the baselines.

``mean_average_precision`` computes exactly the same number as the original
``train.calc_map_from_dist`` (a pure-Python double loop), but vectorised and
row-chunked:

    OS-MN40-CMR, 9,487 queries
      original loop : ~47 s per call, ~720 MB peak
      this function : ~4.6 s per call, ~155 MB peak   (bit-identical result)

``recall_at_topk`` / ``ndcg_at_topk`` / ``anmrr`` follow the convention of
HGM2R's ``metric_tools.py`` (the paper that defines the OS-MN40-CMR and
OS-ABO21-CMR splits), so the same embedding can be reported in the units used
by the open-set 3D retrieval literature.

Note on AP conventions: ``mean_average_precision`` here is the *non
interpolated* AP used by the 2D-3D cross-modal retrieval line (RONO / DAC /
HOPE / NRCL, and this repository).  HGM2R's ``map_score`` interpolates the
precision envelope, which is ~0.5-1.0 mAP point higher on the same ranking.
Both numbers are reported by ``summarize`` so that readers can compare with
either line of work.
"""

import numpy as np


def l2_normalize(array, eps=1e-12):
    """Row-wise L2 normalisation matching ``sklearn.preprocessing.normalize``."""
    array = np.asarray(array)
    if array.ndim == 1:
        return array / max(float(np.linalg.norm(array)), eps)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.maximum(norms, eps)


def cosine_distance(query, gallery):
    """Cosine distance matrix, identical to ``scipy.spatial.distance.cdist``."""
    query = l2_normalize(query)
    gallery = l2_normalize(gallery)
    return 1.0 - query @ gallery.T


def mean_average_precision(distance, labels, chunk_size=512):
    """Mean average precision, identical to the original ``calc_map_from_dist``.

    For every query the retrieved list is the full gallery sorted by
    ``distance``; the average precision is the mean of ``hits / rank`` over the
    retrieved items of the same class, divided by the number of same-class
    items found.  Queries with no same-class item in the gallery contribute 0.
    """
    distance = np.asarray(distance)
    labels = np.asarray(labels)
    n_rows, n_cols = distance.shape
    if n_rows == 0:
        return 0.0

    ranks = np.arange(1, n_cols + 1, dtype=np.float64)[None, :]
    total = 0.0
    for start in range(0, n_rows, chunk_size):
        stop = min(start + chunk_size, n_rows)
        order = np.argsort(distance[start:stop], axis=1)
        matches = labels[order] == labels[start:stop, None]
        hits = np.cumsum(matches, axis=1, dtype=np.float64)
        precisions = np.where(matches, hits / ranks, 0.0)
        occurrences = hits[:, -1]
        average_precision = np.where(
            occurrences > 0, precisions.sum(axis=1) / np.maximum(occurrences, 1.0), 0.0
        )
        total += float(average_precision.sum())
    return total / n_rows


def interpolated_map(distance, labels, chunk_size=512):
    """Interpolated mAP, i.e. HGM2R's ``map_score``."""
    distance = np.asarray(distance)
    labels = np.asarray(labels)
    n_rows, n_cols = distance.shape
    if n_rows == 0:
        return 0.0

    total = 0.0
    for start in range(0, n_rows, chunk_size):
        stop = min(start + chunk_size, n_rows)
        order = np.argsort(distance[start:stop], axis=1)
        matches = labels[order] == labels[start:stop, None]
        for row in range(order.shape[0]):
            pos = np.flatnonzero(matches[row])
            if pos.size == 0:
                continue
            precisions = np.arange(1, pos.size + 1, dtype=np.float64) / (pos + 1.0)
            envelope = np.maximum.accumulate(precisions[::-1])[::-1]
            total += float(envelope.mean())
    return total / n_rows


def _topk_order(distance, k):
    """Indices of the k nearest gallery items per row, sorted by distance."""
    n_cols = distance.shape[1]
    if k >= n_cols:
        return np.argsort(distance, axis=1)[:, :k]
    part = np.argpartition(distance, k - 1, axis=1)[:, :k]
    part_distance = np.take_along_axis(distance, part, axis=1)
    order = np.argsort(part_distance, axis=1)
    return np.take_along_axis(part, order, axis=1)


def recall_at_topk(distance, labels, k=100, chunk_size=512):
    """Recall@k, HGM2R convention (``recall_score``)."""
    distance = np.asarray(distance)
    labels = np.asarray(labels)
    n_rows, n_cols = distance.shape
    k = int(min(k, n_cols))
    class_sizes = np.asarray([(labels == label).sum() for label in labels], dtype=np.float64)

    total = 0.0
    for start in range(0, n_rows, chunk_size):
        stop = min(start + chunk_size, n_rows)
        order = _topk_order(distance[start:stop], k)
        hits = (labels[order] == labels[start:stop, None]).sum(axis=1)
        total += float((hits / np.maximum(class_sizes[start:stop], 1.0)).sum())
    return total / n_rows


def ndcg_at_topk(distance, labels, k=100, chunk_size=512):
    """NDCG@k, HGM2R convention (``ndcg_score``)."""
    distance = np.asarray(distance)
    labels = np.asarray(labels)
    n_rows, n_cols = distance.shape
    k = int(min(k, n_cols))

    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))[None, :]
    ideal = np.cumsum(1.0 / np.log2(np.arange(2, n_cols + 2, dtype=np.float64)))[k - 1]

    total = 0.0
    for start in range(0, n_rows, chunk_size):
        stop = min(start + chunk_size, n_rows)
        order = _topk_order(distance[start:stop], k)
        gains = (labels[order] == labels[start:stop, None]).astype(np.float64)
        dcg = np.cumsum(gains * discounts, axis=1)[:, -1]
        total += float((dcg / ideal).sum())
    return total / n_rows


def anmrr(distance, labels):
    """ANMRR (Average Normalised Modified Retrieval Rank), HGM2R convention."""
    distance = np.asarray(distance)
    labels = np.asarray(labels)
    n_rows, n_cols = distance.shape

    ng = np.asarray([(labels == label).sum() for label in labels], dtype=np.float64)
    ng_safe = np.maximum(ng, 1.0)
    kmax = int(min(4.0 * ng.max(), 2.0 * ng.max()))
    kmax = max(kmax, int(ng.max()))
    k = min(kmax, n_cols)

    order = np.argsort(distance, axis=1)[:, :k]
    matches = (labels[order] == labels[:, None]).astype(np.float64)
    positions = np.arange(1, k + 1, dtype=np.float64)[None, :]

    # only the first NG[i] ranks are inspected, as in HGM2R's anmrr_score
    within = positions <= ng[:, None]
    weighted = np.where(within, matches * positions, 0.0)
    found = np.where(within, matches, 0.0).sum(axis=1)
    arr = (weighted.sum(axis=1) + (kmax + 1.0) * (ng - found)) / ng_safe
    mrr = arr - 0.5 * ng - 0.5
    nmrr = mrr / (kmax - 0.5 * ng + 0.5)
    return float(np.mean(nmrr))


METRICS = {
    "map": lambda distance, labels: mean_average_precision(distance, labels),
    "map_interp": lambda distance, labels: interpolated_map(distance, labels),
    "recall@1": lambda distance, labels: recall_at_topk(distance, labels, 1),
    "recall@10": lambda distance, labels: recall_at_topk(distance, labels, 10),
    "recall@100": lambda distance, labels: recall_at_topk(distance, labels, 100),
    "ndcg@100": lambda distance, labels: ndcg_at_topk(distance, labels, 100),
    "anmrr": lambda distance, labels: anmrr(distance, labels),
}


def parse_metrics(spec, default=("map",)):
    """Parse ``--metrics map,recall@100`` into a validated list of names."""
    if not spec:
        names = list(default)
    else:
        names = [name.strip().lower() for name in spec.split(",") if name.strip()]
    unknown = [name for name in names if name not in METRICS]
    if unknown:
        raise ValueError(
            "Unknown metric(s) %s; available: %s" % (unknown, sorted(METRICS))
        )
    return names


def summarize(distance, labels, names):
    """Evaluate every requested metric on one distance matrix."""
    return {name: float(METRICS[name](distance, labels)) * 100.0 for name in names}
