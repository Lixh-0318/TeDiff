import json
import os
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


MODELNET10_SEEN_CLASSES = [2, 8]
MODELNET10_UNSEEN_CLASSES = [0, 1, 3, 4, 5, 6, 7, 9]


def load_split_records(h5_dir, split):
    split_name = "train_seen" if split == "train" else "test_unseen"
    manifest_path = os.path.join(h5_dir, "splits", "%s.json" % split_name)
    if os.path.exists(manifest_path):
        with open(manifest_path, "r") as file_obj:
            records = json.load(file_obj)
        if not records:
            raise RuntimeError("Empty manifest: %s" % manifest_path)
        return records

    records = []
    indices = [0, 1] if split == "train" else [0]
    for index in indices:
        h5_path = os.path.join(h5_dir, "%s%s.h5" % (split, index))
        json_path = os.path.join(h5_dir, "%s%s_id2file.json" % (split, index))
        if not os.path.exists(h5_path) or not os.path.exists(json_path):
            continue

        with open(json_path, "r") as file_obj:
            paths = json.load(file_obj)
        with h5py.File(h5_path, "r") as file_obj:
            labels = file_obj["label"][:].astype("int64").flatten()

        if len(paths) != len(labels):
            raise RuntimeError(
                "%s has %d ids but %s has %d labels" %
                (json_path, len(paths), h5_path, len(labels)))
        for path, label in zip(paths, labels):
            records.append({
                "obj": path.split("/")[-1].split(".")[0],
                "label": int(label),
            })

    if not records:
        raise RuntimeError("No ModelNet10 %s records found in %s" %
                           (split, h5_dir))
    return records


def load_feature_dict(path, records=None):
    if path is None:
        return {}
    if path.endswith((".pt", ".pth")):
        features = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(features, dict):
            raise ValueError("Expected a dict feature file: %s" % path)
        return {
            str(key).split("/")[-1].split(".")[0]: value
            for key, value in features.items()
        }
    features = np.load(path, allow_pickle=True)
    if isinstance(features, np.ndarray) and features.dtype == object and features.shape == ():
        features = features.item()
    if isinstance(features, dict):
        return {
            str(key).split("/")[-1].split(".")[0]: value
            for key, value in features.items()
        }
    if not isinstance(features, np.ndarray):
        raise ValueError("Unsupported feature format: %s" % path)
    if records is None:
        raise RuntimeError("Array feature file requires records for alignment: %s" % path)
    if len(features) != len(records):
        raise RuntimeError(
            "%s has %d features but split has %d records" %
            (path, len(features), len(records)))
    return {record["obj"]: features[i] for i, record in enumerate(records)}


def sample_views(features, num_views):
    features = np.asarray(features.cpu() if isinstance(features, torch.Tensor)
                          else features)
    if features.ndim == 1:
        return features
    view_count = features.shape[0]
    if view_count <= 0:
        raise RuntimeError("Feature has no views")
    indices = np.random.choice(
        view_count, size=num_views, replace=view_count < num_views)
    return features[indices]


class ModelNet10FeatureDataset(Dataset):
    def __init__(self, h5_dir, mv_feat_path, mv_feat_test_path,
                 depth_feat_path, depth_feat_test_path,
                 pc_train_feat_path, pc_test_feat_path,
                 partition, seen_classes, unseen_classes,
                 train_img_views=2, eval_img_views=2):
        self.partition = partition
        self.train_img_views = train_img_views
        self.eval_img_views = eval_img_views

        split_name = "train_seen" if partition == "train" else "test_unseen"
        manifest_path = os.path.join(h5_dir, "splits", "%s.json" % split_name)
        if os.path.exists(manifest_path):
            with open(manifest_path, "r") as file_obj:
                records = json.load(file_obj)
            if not records:
                raise RuntimeError("Empty manifest: %s" % manifest_path)
            self.items = [{
                "obj": record["object_id"],
                "label": int(record["mapped_label"]),
                "ori_label": int(record["original_label"]),
            } for record in records]
            self.image_features = load_feature_dict(mv_feat_path)
            self.image_features.update(load_feature_dict(mv_feat_test_path))
            self.depth_features = load_feature_dict(depth_feat_path)
            self.depth_features.update(load_feature_dict(depth_feat_test_path))
            self.pc_features = load_feature_dict(pc_train_feat_path, records)
            self.pc_features.update(load_feature_dict(pc_test_feat_path, records))
        else:
            train_records = load_split_records(h5_dir, "train")
            test_records = load_split_records(h5_dir, "test")
            all_records = train_records + test_records

            self.image_features = load_feature_dict(mv_feat_path)
            self.image_features.update(load_feature_dict(mv_feat_test_path))
            self.depth_features = load_feature_dict(depth_feat_path)
            self.depth_features.update(load_feature_dict(depth_feat_test_path))
            self.pc_features = load_feature_dict(
                pc_train_feat_path, train_records)
            self.pc_features.update(load_feature_dict(
                pc_test_feat_path, test_records))

            classes = seen_classes if partition == "train" else unseen_classes
            allowed = set(classes)
            label_map = {label: index for index, label in enumerate(classes)}
            self.items = []
            for record in all_records:
                object_name = record["obj"]
                label = record["label"]
                if label not in allowed:
                    continue
                if (object_name not in self.image_features or
                        object_name not in self.pc_features or
                        object_name not in self.depth_features):
                    continue
                self.items.append({
                    "obj": object_name,
                    "label": label_map[label],
                    "ori_label": label,
                })

        if not self.items:
            raise RuntimeError("No ModelNet10 samples found for %s" % partition)
        print(">>> [MN10 DATA] %s | samples=%d" %
              (partition, len(self.items)))

    def __getitem__(self, index):
        item = self.items[index]
        object_name = item["obj"]
        num_views = (self.train_img_views if self.partition == "train"
                     else self.eval_img_views)
        image_feat = torch.as_tensor(sample_views(
            self.image_features[object_name], num_views)).float()
        pc_feat = torch.as_tensor(self.pc_features[object_name]).float()
        depth_feat = torch.as_tensor(self.depth_features[object_name]).float()
        return (
            image_feat,
            (pc_feat, depth_feat),
            int(item["label"]),
            int(item["ori_label"]),
            (index, 0, 1),
        )

    def __len__(self):
        return len(self.items)


def modelnet10_collate_fn(batch):
    images = torch.stack([item[0] for item in batch])
    point_features = (
        torch.stack([item[1][0] for item in batch]),
        torch.stack([item[1][1] for item in batch]),
    )
    labels = torch.tensor([item[2] for item in batch])
    ori_labels = torch.tensor([item[3] for item in batch])
    indices = torch.tensor([item[4] for item in batch])
    return images, point_features, labels, ori_labels, indices
