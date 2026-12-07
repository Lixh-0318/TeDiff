<div align="center">

# TeDiff

### Test-Time Diffusion for Open-Set 2D-3D Cross-Modal Retrieval

**AAAI 2027**

Xianhe Li, Jie Yu, Wenjie Wang, Xinwei He, Yulong Wang

Huazhong Agricultural University

[Abstract](#Abstract) | [Results](#results) | [Environment](#environment) | [Datasets](#datasets) | [Training-and-Evaluation](#training-and-evaluation) | [Citation](#citation)

</div>

Official implementation of TeDiff for open-set 2D-3D cross-modal retrieval.

## Abstract

Conventional 2D-3D cross-modal retrieval is under the closed-set setting, aiming to learn discriminative cross-modal representations for known, predefined categories. The learned correspondences, however, often generalize poorly to unseen categories in open-world scenarios. In this paper, we first introduce a novel open-set 2D-3D cross-modal retrieval task. Then, we propose a simple but effective framework termed Test-Time Diffusion (TeDiff) for this task. We demonstrate that by utilizing local neighborhood structures within the unseen gallery at test time, TeDiff effectively mitigates the semantic shift from seen to unseen categories. It works by constructing a similarity-aware neighborhood graph over unseen gallery features and performing feature diffusion, thereby strengthening informative local relations while reducing the influence of unreliable connections. With the diffused gallery, we further refine each query representation by aggregating the diffused features of its most relevant cross-modal neighbors, thereby improving the consistency between query and gallery. To bridge the modality gap, we further fuse point cloud geometric representations with visual features extracted from projected depth views for better alignment with 2D representations. Finally, we curate three benchmarks (i.e., OS-MN10-CMR, OS-MN40-CMR, and OS-ABO21-CMR) and conduct extensive evaluations. By re-implementing 12 competitive cross-modal methods as baselines, we show that TeDiff greatly surpasses all counterparts. Remarkably, we achieve substantial mAP gains of 24.36% and 25.54% over the best-performing counterpart on OS-MN10-CMR and OS-MN40-CMR, respectively.

## Results

Paper-reported mAP (%). **Mean** is the arithmetic mean of I2P and P2I mAP.

| Benchmark | Backbone (paper notation) | I2P | P2I | Mean |
| :--- | :---: | ---: | ---: | ---: |
| OS-MN10-CMR | ViT-B | 74.46 | 73.50 | 73.98 |
| OS-MN10-CMR | ViT-G | **76.80** | **76.07** | **76.43** |
| OS-MN40-CMR | ViT-B | 61.88 | 60.74 | 61.31 |
| OS-MN40-CMR | ViT-G | **63.57** | **64.38** | **63.98** |
| OS-ABO21-CMR | ViT-B | 62.94 | 63.27 | 63.10 |
| OS-ABO21-CMR | ViT-G | **69.29** | **67.22** | **68.26** |

Relevance is defined by category: all gallery objects sharing a query's category are relevant, including its paired instance. Evaluation averages AP over queries.

## Environment

The training code requires Linux, an NVIDIA GPU, CUDA-enabled PyTorch, NumPy, SciPy, scikit-learn, and h5py. Install PyTorch for your CUDA environment using the [official installation instructions](https://pytorch.org/get-started/locally/), then install the remaining core dependencies:

```bash
pip install numpy scipy scikit-learn h5py
```

The exact tested Python, PyTorch, CUDA, and dependency versions will be provided with the reproducibility release. The command above lists dependencies; it is not a version-pinned environment.

## Datasets

### Benchmark splits

| Benchmark | Seen categories | Unseen categories | Train objects | Test objects |
| :--- | ---: | ---: | ---: | ---: |
| OS-MN10-CMR | 2 | 8 | 1,481 | 3,418 |
| OS-MN40-CMR | 8 | 32 | 2,821 | 9,487 |
| OS-ABO21-CMR | 4 | 17 | 1,082 | 5,557 |

Use the fixed benchmark splits. Randomly resplitting categories defines a different experiment.

### Download status

| Resource | Availability |
| :--- | :--- |
| Paper | Public link to be added |
| Benchmark split manifests | Download link to be added |
| Pre-extracted RGB, point-cloud, and depth features | Download links to be added |
| Trained TeDiff checkpoints | Download links to be added |

### Feature inputs

The provided training pipeline uses three pre-extracted inputs per object:

| Input | Description |
| :--- | :--- |
| RGB image features | Per-view image descriptors; the main setting uses two RGB views |
| Point-cloud features | Geometric descriptors from the pretrained point-cloud encoder |
| Depth features | Visual descriptors derived from ten rendered depth views |

Features are matched by object identity. Keep object identifiers, labels, and feature keys consistent across all modalities and splits.

### OS-MN40-CMR directory layout

The default root is `/home/data/openset-data/OS-MN40-CMR`. Override it with `--dataset_dir` when using a different location.

```text
OS-MN40-CMR/
├── splits/
│   ├── train_seen.json
│   └── test_unseen.json
└── features/
    ├── b16/
    │   ├── image_b16_train_seen.pt
    │   ├── image_b16_test_unseen.pt
    │   ├── pc_b16_train_seen.pt
    │   ├── pc_b16_test_unseen.pt
    │   ├── depth_b16_train_seen.pt
    │   └── depth_b16_test_unseen.pt
    └── bigG14/
        ├── image_bigG14_train_seen.pt
        ├── image_bigG14_test_unseen.pt
        ├── pc_bigG14_train_seen.pt
        ├── pc_bigG14_test_unseen.pt
        ├── depth_bigG14_train_seen.pt
        └── depth_bigG14_test_unseen.pt
```

Each MN40 split manifest is a JSON list with records containing:

```json
[
  {
    "object_id": "object_identifier",
    "original_label": 0,
    "mapped_label": 0
  }
]
```

The example illustrates the schema, not an actual benchmark record. `original_label` is used for retrieval evaluation; `mapped_label` supplies the training label. Each feature file is a serialized dictionary keyed by object identifier. The MN40 loader also accepts a dictionary containing `us` and `feats`.

The configuration names are `b16` (512-dimensional inputs) and `bigG14` (1280-dimensional inputs) in `tools/feature_config.py`.

## Training and Evaluation

Run commands from the code repository root, where `train_dual.py` is located.

### OS-MN40-CMR: B/16

After preparing the features and split manifests, run:

```bash
CUDA_VISIBLE_DEVICES=0 python -u train_dual.py \
    --dataset_dir /home/data/openset-data/OS-MN40-CMR \
    --feat_backbone b16 \
    --save ./checkpoints_final_v4/mn40_b16_full \
    --batch_size 128 \
    --eval_batch_size 64 \
    --epochs 120 \
    --lr 0.001 \
    --lr_pt 0.001 \
    --lr_step 100 \
    --weight_decay 1e-3 \
    --w_inst_c 1.5 \
    --w_intra 1.0 \
    --late_alpha 0.5 \
    --diffusion_k 25 \
    --diffusion_lambda 1.0 \
    --diffusion_tau 0.1 \
    --diffusion_steps 5 \
    --cross_diffusion_k 25 \
    --cross_diffusion_beta 1.0
```

The current MN40 entry point evaluates both retrieval directions every five epochs and saves the pair of checkpoints with the highest mean test mAP:

```text
checkpoints_final_v4/mn40_b16_full/
├── best-img_net.pth
└── best-pt_net.pth
```

The final console summary reports I2P, P2I, Mean, and the selected epoch. This command trains the downstream model and evaluates it during training; it does not load an existing checkpoint for evaluation only.

### Dataset launch scripts

The prepared code includes launch scripts for all three benchmarks:

| Benchmark | Training entry point | Launch script |
| :--- | :--- | :--- |
| OS-MN10-CMR | `train_modelnet10.py` | `train_modelnet10.sh` |
| OS-MN40-CMR | `train_dual.py` | `train.sh` |
| OS-ABO21-CMR | `train_abo.py` | `train_abo.sh` |

Before launching, set the dataset and metadata paths in the selected script to your local locations. The prepared scripts run both `b16` and `bigG14` configurations sequentially.

```bash
# OS-MN10-CMR
CUDA_VISIBLE_DEVICES=0 bash train_modelnet10.sh

# OS-MN40-CMR
CUDA_VISIBLE_DEVICES=0 bash train.sh

# OS-ABO21-CMR
CUDA_VISIBLE_DEVICES=0 bash train_abo.sh
```

The root argument is dataset-specific: MN10 uses `--h5_dir`, MN40 uses `--dataset_dir`, and ABO uses `--dataset_root` together with metadata and HDF5 paths. Check the corresponding entry point for its supported feature-file arguments:

```bash
python train_modelnet10.py --help
python train_dual.py --help
python train_abo.py --help
```

### Reproducibility notes

- The current training entries initialize Python, NumPy, and PyTorch with seed `2000`. Exact results can still depend on software versions, hardware, and GPU operations.
- RGB view sampling is part of the data pipeline. In the MN40 loader, two views are sampled in both training and evaluation when an object has multiple stored views. Keep the original feature pool and sampling protocol when comparing results.
- GND and CMQR use the gallery descriptors of the evaluated retrieval direction. A changed gallery requires rebuilding its diffusion result.
- Paper results above are reference values; reproduction logs and downloadable checkpoints will accompany the release.

## Repository Structure

```text
TeDiff/
├── models/                 # Image and point/depth projection modules
├── losses/                 # Cross-modal and supervised contrastive losses
├── tools/                  # Dataset loaders and feature configuration
├── data_split/             # Split resources in the prepared code package
├── train_dual.py           # OS-MN40-CMR training and shared evaluation
├── train_modelnet10.py     # OS-MN10-CMR training
├── train_abo.py            # OS-ABO21-CMR training
├── train.sh
├── train_modelnet10.sh
└── train_abo.sh
```

For MN40, the runtime split manifests must be under the dataset root's `splits/` directory, as shown above.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{li2027tediff,
  title={TeDiff: Test-Time Diffusion for Open-Set 2D-3D Cross-Modal Retrieval},
  author={Li, Xianhe and Yu, Jie and Wang, Wenjie and He, Xinwei and Wang, Yulong},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

## Acknowledgments

We thank the developers of [ULIP](https://github.com/salesforce/ULIP), [CLIP](https://github.com/openai/CLIP), and [OpenCLIP](https://github.com/mlfoundations/open_clip) for making their pretrained models and tools available to the research community.

## Contact

For questions about the implementation or reproduction, please open an issue in this repository.
