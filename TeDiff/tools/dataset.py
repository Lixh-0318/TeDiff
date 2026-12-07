import gc
import json
import os
import random
import sys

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


_FEATURE_CACHE = {}


def normalize_feature_dict(features):
    if isinstance(features, dict) and "us" in features and "feats" in features:
        features = dict(zip(features["us"], features["feats"]))
    if not isinstance(features, dict):
        raise ValueError("Unsupported pre-extracted feature format")

    return {
        str(key).split("/")[-1].split(".")[0]: value
        for key, value in features.items()
    }


def merge_feature_dicts(train_features, test_features):
    overlap = set(train_features) & set(test_features)
    if overlap:
        raise ValueError("Duplicate feature keys across train/test: %s" %
                         sorted(overlap)[:10])
    merged = dict(train_features)
    merged.update(test_features)
    return merged


class ModelNet_Dataset(Dataset):
    def __init__(self, dataset_dir, partition, img_feat_name, pc_feat_name,
                 depth_feat_name):
        self.dataset_dir = dataset_dir
        self.partition = partition

        if partition not in ("train", "test"):
            raise ValueError("Unsupported partition: %s" % partition)

        split_name = "train_seen" if partition == "train" else "test_unseen"
        manifest_path = os.path.join(dataset_dir, "splits", "%s.json" % split_name)
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError("Missing open-set split manifest: %s" %
                                    manifest_path)

        with open(manifest_path, "r") as file_obj:
            records = json.load(file_obj)
        if not records:
            raise RuntimeError("Empty manifest: %s" % manifest_path)

        self.object_paths = [record["object_id"] for record in records]
        self.ori_labels = np.asarray(
            [record["original_label"] for record in records], dtype="int64")
        self.labels = np.asarray(
            [record["mapped_label"] for record in records], dtype="int64")

        self.image_features = self._load_feature_pool(img_feat_name)
        self.pc_features = self._load_feature_pool(pc_feat_name)
        self.depth_features = self._load_feature_pool(depth_feat_name)

        print(">>> [MN40 DATA] %s | samples=%d" %
              (partition, len(self.labels)))

    def _load_feature_pool(self, feature_name):
        train_path = self._find_feature_path(feature_name, "train")
        test_path = self._find_feature_path(feature_name, "test")
        cache_key = (train_path, test_path)
        if cache_key not in _FEATURE_CACHE:
            train_obj = torch.load(
                train_path, map_location="cpu", weights_only=False)
            test_obj = torch.load(
                test_path, map_location="cpu", weights_only=False)
            _FEATURE_CACHE[cache_key] = merge_feature_dicts(
                normalize_feature_dict(train_obj),
                normalize_feature_dict(test_obj),
            )
            del train_obj, test_obj
            gc.collect()
        return _FEATURE_CACHE[cache_key]

    def _find_feature_path(self, feature_name, split):
        possible_names = [
            "%s_%s.pt" % (feature_name, "train_seen" if split == "train" else "test_unseen"),
            "%s_%s" % (feature_name, "train_seen" if split == "train" else "test_unseen"),
            "%s_%s.pt" % (feature_name, split),
            "%s_%s" % (feature_name, split),
            "%s_%s.pt" % (feature_name, "eval" if split == "test" else "train"),
            "%s_%s" % (feature_name, "eval" if split == "test" else "train"),
            "%s.pt" % feature_name,
            feature_name,
        ]
        bases = [
            self.dataset_dir,
            os.path.join(self.dataset_dir, "features"),
            os.path.join(self.dataset_dir, "modelnet40_ply_hdf5_2048"),
        ]
        for name in possible_names:
            for base in bases:
                path = os.path.join(base, name)
                if os.path.exists(path):
                    return path
        raise FileNotFoundError(
            "Could not find feature file %s for %s" % (feature_name, split))

    def __getitem__(self, index):
        object_name = str(self.object_paths[index]).replace("\\", "/").split("/")[-1].split(".")[0]

        image_views = self.image_features[object_name]
        view_indices = random.sample(range(image_views.shape[0]), 2)
        image_feat = torch.as_tensor(image_views[view_indices]).float()
        pc_feat = torch.as_tensor(self.pc_features[object_name]).float()
        depth_feat = torch.as_tensor(self.depth_features[object_name]).float()

        return (
            image_feat,
            (pc_feat, depth_feat),
            int(self.labels[index]),
            int(self.ori_labels[index]),
            (index, view_indices[0], view_indices[1]),
        )

    def __len__(self):
        return len(self.labels)


def collate_fn(batch):
    images = torch.stack([item[0] for item in batch])
    point_features = (
        torch.stack([item[1][0] for item in batch]),
        torch.stack([item[1][1] for item in batch]),
    )
    labels = torch.tensor([item[2] for item in batch])
    ori_labels = torch.tensor([item[3] for item in batch])
    indices = torch.tensor([item[4] for item in batch])
    return images, point_features, labels, ori_labels, indices
