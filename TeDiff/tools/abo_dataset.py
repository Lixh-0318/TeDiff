import json
import random
import sys

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


try:
    import numpy.core as numpy_core
    import numpy.core.fromnumeric as numpy_fromnumeric
    import numpy.core.multiarray as numpy_multiarray
    import numpy.core.numeric as numpy_numeric

    sys.modules["numpy._core"] = numpy_core
    sys.modules["numpy._core.fromnumeric"] = numpy_fromnumeric
    sys.modules["numpy._core.multiarray"] = numpy_multiarray
    sys.modules["numpy._core.numeric"] = numpy_numeric
except Exception as exc:
    print(">>> [WARN] numpy._core compatibility patch failed:", exc)


ABO_CORE_SEEN_CLASSES = [
    "table",
    "tent",
    "plant or flower pot",
    "mirror",
]

ABO_CORE_UNSEEN_CLASSES = [
    "chair",
    "exercise weight",
    "cart",
    "shelf",
    "cabinet",
    "lamp",
    "bed",
    "container or basket",
    "dresser",
    "picture frame or painting",
    "ottoman",
    "fan",
    "bench",
    "vase",
    "pillow",
    "ladder",
    "sofa",
]


def load_abo_metadata(path):
    with open(path, "r") as file_obj:
        data = json.load(file_obj)
    items = data.values() if isinstance(data, dict) else data
    return {
        item["id"]: item
        for item in items
        if isinstance(item, dict) and "id" in item and "category" in item
    }


def parse_uid_asin(uid):
    if isinstance(uid, bytes):
        uid = uid.decode("utf-8")
    return str(uid).split("/")[-1]


def load_torch_feature_dict(path):
    features = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(features, dict):
        raise ValueError("Expected a dict feature file: %s" % path)
    return {parse_uid_asin(key): value for key, value in features.items()}


def load_pc_feature_dict(feature_path, h5_path):
    if feature_path.endswith((".pt", ".pth")):
        return load_torch_feature_dict(feature_path)

    features = np.load(feature_path, allow_pickle=True)
    with h5py.File(h5_path, "r") as file_obj:
        if "uid" not in file_obj:
            raise KeyError("H5 file has no 'uid' field: %s" % h5_path)
        uids = file_obj["uid"][:]

    if len(features) != len(uids):
        raise ValueError(
            "Point-cloud feature count mismatch: %s has %d, %s has %d" %
            (feature_path, len(features), h5_path, len(uids)))

    return {
        parse_uid_asin(uid): features[index]
        for index, uid in enumerate(uids)
    }


def load_h5_uid_set(h5_path):
    with h5py.File(h5_path, "r") as file_obj:
        if "uid" not in file_obj:
            raise KeyError("H5 file has no 'uid' field: %s" % h5_path)
        return {parse_uid_asin(uid) for uid in file_obj["uid"][:]}


def merge_feature_dicts(*paths):
    merged = {}
    for path in paths:
        if path is None:
            continue
        overlap = set(merged) & set(load_torch_feature_dict(path))
        features = load_torch_feature_dict(path)
        if overlap:
            raise ValueError("Duplicate feature keys across files: %s" %
                             sorted(overlap)[:10])
        merged.update(features)
    return merged


def load_combined_pc_features(train_feature_path, test_feature_path,
                              train_h5_path, test_h5_path):
    train_features = load_pc_feature_dict(train_feature_path, train_h5_path)
    test_features = load_pc_feature_dict(test_feature_path, test_h5_path)
    overlap = set(train_features) & set(test_features)
    if overlap:
        raise ValueError("Duplicate ASINs across ABO train/test: %s" %
                         sorted(overlap)[:10])
    train_features.update(test_features)
    return train_features


def sample_views(features, num_views, random_sample=True):
    if num_views is None or features.ndim != 2:
        return features
    view_count = features.shape[0]
    if view_count == num_views:
        return features
    if view_count > num_views:
        if random_sample:
            indices = random.sample(range(view_count), num_views)
        else:
            indices = np.linspace(0, view_count - 1, num_views).round().astype(int)
        return features[indices]
    if random_sample:
        indices = [random.randrange(view_count) for _ in range(num_views)]
    else:
        indices = np.arange(num_views) % view_count
    return features[indices]


class ABOFeatureDataset(Dataset):
    def __init__(self, metadata_path, mv_feat_path, depth_feat_path,
                 pc_train_feat_path, pc_test_feat_path,
                 h5_train_path, h5_test_path,
                 partition, seen_classes, unseen_classes,
                 mv_feat_test_path=None, depth_feat_test_path=None,
                 train_img_views=2, eval_img_views=2,
                 random_train_views=True, partition_mode="core_pool"):
        self.partition = partition
        self.train_img_views = train_img_views
        self.eval_img_views = eval_img_views
        self.random_train_views = random_train_views

        self.metadata = load_abo_metadata(metadata_path)
        self.image_features = merge_feature_dicts(mv_feat_path, mv_feat_test_path)
        self.depth_features = merge_feature_dicts(
            depth_feat_path, depth_feat_test_path)
        self.pc_features = load_combined_pc_features(
            pc_train_feat_path,
            pc_test_feat_path,
            h5_train_path,
            h5_test_path,
        )

        if partition_mode == "core_pool":
            partition_ids = load_h5_uid_set(h5_train_path) | load_h5_uid_set(h5_test_path)
        else:
            h5_path = h5_train_path if partition == "train" else h5_test_path
            partition_ids = load_h5_uid_set(h5_path)

        classes = seen_classes if partition == "train" else unseen_classes
        allowed = set(classes)
        label_map = {name: index for index, name in enumerate(classes)}
        shared_ids = (
            set(self.image_features) &
            set(self.pc_features) &
            set(self.depth_features) &
            partition_ids
        )

        self.items = []
        missing_metadata = 0
        for asin in sorted(shared_ids):
            item = self.metadata.get(asin)
            if item is None:
                missing_metadata += 1
                continue
            category = item["category"]
            if category in allowed:
                self.items.append((asin, category, label_map[category]))

        if not self.items:
            raise RuntimeError("No ABO samples found for %s" % partition)
        print(">>> [ABO DATA] %s | mode=%s | classes=%d | samples=%d | "
              "missing_meta_for_shared=%d" %
              (partition, partition_mode, len(classes), len(self.items),
               missing_metadata))

    def __getitem__(self, index):
        asin, _, label = self.items[index]
        num_views = self.train_img_views if self.partition == "train" else self.eval_img_views
        image_feat = sample_views(
            torch.as_tensor(self.image_features[asin]).float(),
            num_views,
            random_sample=self.random_train_views,
        )
        pc_feat = torch.as_tensor(self.pc_features[asin]).float()
        depth_feat = torch.as_tensor(self.depth_features[asin]).float()
        return image_feat, (pc_feat, depth_feat), int(label), int(label), index

    def __len__(self):
        return len(self.items)


def abo_collate_fn(batch):
    images = torch.stack([item[0] for item in batch])
    point_features = (
        torch.stack([item[1][0] for item in batch]),
        torch.stack([item[1][1] for item in batch]),
    )
    labels = torch.tensor([item[2] for item in batch])
    ori_labels = torch.tensor([item[3] for item in batch])
    indices = torch.tensor([item[4] for item in batch])
    return images, point_features, labels, ori_labels, indices
