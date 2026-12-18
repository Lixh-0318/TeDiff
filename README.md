<div align="center">

# TeDiff

### Test-Time Diffusion for Open-Set 2D-3D Cross-Modal Retrieval

**AAAI 2027**

<p align="center">
  <b>Xianhe Li</b><sup>1,2,3</sup>,
  <b>Jie Yu</b><sup>1,2,3</sup>,
  <b>Wenjie Wang</b><sup>1,2,3</sup>,
  <b>Xinwei He</b><sup>1,2,3,*</sup>,
  <b>Yulong Wang</b><sup>1,2,3,*</sup>
</p>

<p align="center">
  <sup>1</sup>Engineering Research Center of Intelligent Technology for Agriculture, Ministry of Education, China<br>
  <sup>2</sup>College of Informatics, Huazhong Agricultural University, China<br>
  <sup>3</sup>Key Laboratory of Smart Farming Technology for Agricultural Animals, Ministry of Agriculture and Rural Affairs, China
</p>

 [Abstract](TeDiff-#abstract) | [Framework](#framework) | [Environment](#environment) | [Datasets](#datasets) | [Training-and-Testing](#training-and-testing) | [Paper](http://arxiv.org/abs/2612.28135) 
</div>

## Abstract

Conventional 2D-3D cross-modal retrieval is under the closed-set setting, aiming to learn discriminative cross-modal representations for known, predefined categories. The learned correspondences, however, often generalize poorly to unseen categories in open-world scenarios. In this paper, we first introduce a novel open-set 2D-3D cross-modal retrieval task. Then, we propose a simple but effective framework termed Test-Time Diffusion (TeDiff) for this task. We demonstrate that by utilizing local neighborhood structures within the unseen gallery at test time, TeDiff effectively mitigates the semantic shift from seen to unseen categories. It works by constructing a similarity-aware neighborhood graph over unseen gallery features and performing feature diffusion, thereby strengthening informative local relations while reducing the influence of unreliable connections. With the diffused gallery, we further refine each query representation by aggregating the diffused features of its most relevant cross-modal neighbors, thereby improving the consistency between query and gallery. To bridge the modality gap, we further fuse point cloud geometric representations with visual features extracted from projected depth views for better alignment with 2D representations. Finally, we curate three benchmarks (i.e., OS-MN10-CMR, OS-MN40-CMR, and OS-ABO21-CMR) and conduct extensive evaluations. By re-implementing 12 competitive cross-modal methods as baselines, we show that TeDiff greatly surpasses all counterparts. Remarkably, we achieve substantial mAP gains of 24.36% and 25.54% over the best-performing counterpart on OS-MN10-CMR and OS-MN40-CMR, respectively.

## Framework
![TeDiff framework](TeDiff/framework/framework.png)

Overview of our framework. During training, image features are aligned with both point cloud geometric features and visual-domain features to learn cross-modal representations. During inference, (a) Geometry-Visual Representation Fusion (GVRF) integrates the geometric and visual-domain features into more discriminative 3D embeddings. (b) Gallery Neighborhood Diffusion (GND) enhances gallery representations by propagating features over a similarity-aware neighborhood graph, while (c) Cross Modal Query Refinement (CMQR) updates query representations using informative cross-modal neighbors from the diffused gallery.
## Environment


- Python 3.8.20
- PyTorch 2.1.0 (CUDA 11.8)
- NumPy 1.23.5
- SciPy 1.10.1
- scikit-learn 1.3.2
- h5py 3.7.0

### Installation

Create a Conda environment:

```bash
conda create -n tediff python=3.8.20 -y
conda activate tediff
```

Install PyTorch with CUDA 11.8 support:

```bash
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118
```

Install the remaining dependencies:

```bash
pip install numpy==1.23.5 scipy==1.10.1 scikit-learn==1.3.2 h5py==3.7.0
```

## Datasets

Our benchmarks are constructed from the datasets provided by [RONO](https://github.com/penghu-cs/RONO/tree/ModelNet) and [HGM²R](https://github.com/iMoonLab/HGM2R), following the data splits of HGM²R. Point-cloud features are extracted using PointBert. Depth views are rendered using the [PointCLIP](https://github.com/ZrrSkywalker/PointCLIP) rendering pipeline. Both RGB images and rendered depth views are encoded using the pretrained CLIP image encoder. We provide the raw data, fixed train/test splits, and pre-extracted features for reproduction.

### Benchmark splits

| Benchmark | Seen categories | Unseen categories | Train objects | Test objects |
| :--- | ---: | ---: | ---: | ---: |
| OS-MN10-CMR | 2 | 8 | 1,481 | 3,418 |
| OS-MN40-CMR | 8 | 32 | 2,821 | 9,487 |
| OS-ABO21-CMR | 4 | 17 | 1,082 | 5,557 |


### Download

Each package includes raw data, fixed train/test splits, and pre-extracted features.

| Dataset | Download |
| :--- | :--- |
| OS-MN10-CMR | [MN10](https://huggingface.co/datasets/Lixh-0318/TeDiff/tree/main/OS-MN10-CMR) |
| OS-MN40-CMR | [MN40](https://huggingface.co/datasets/Lixh-0318/TeDiff/tree/main/OS-MN40-CMR) |
| OS-ABO21-CMR | [ABO21](https://huggingface.co/datasets/Lixh-0318/TeDiff/tree/main/OS-ABO-CMR) |

Download and extract the data packages, then update the dataset paths in the corresponding training scripts.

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

The configuration names are `b16` (512-dimensional inputs) and `bigG14` (1280-dimensional inputs) in `tools/feature_config.py`.

## Training-free test-time baselines

GND and CMQR have **no learnable parameters**: they operate only on the frozen
embeddings of the test set.  The same post-processing can be applied to the
embeddings of any baseline, and both modules have well-known predecessors:

| TeDiff component | Equivalent in the retrieval literature |
| :--- | :--- |
| GND | manifold diffusion (Iscen et al., CVPR 2017) |
| CMQR (`--cross_diffusion_beta 1.0`) | alpha-query expansion, alpha-QE (Chum et al., ICCV 2007) |
| gallery-side expansion | database-side augmentation, DBA (Arandjelovic & Zisserman, CVPR 2012) |

`transductive_baselines.py` evaluates all of them, plus k-reciprocal re-ranking
(Zhong et al., CVPR 2017), on the same embeddings, so that the part of the gap
coming from the representation and the part coming from the test-time procedure
can be separated:

```bash
# frozen features of OS-MN40-CMR  ->  the "no training at all" reference
python transductive_baselines.py \
    --dataset_dir /home/data/openset-data/OS-MN40-CMR --feat_backbone b16

# any other embedding (torch.save-ed dict with image/pc/depth/labels)
python transductive_baselines.py --embeddings my_baseline_test.pt \
    --methods cosine,gnd_cmqr --json result.json
```

The script is self-contained (no import from the training code) so that it can
be run against an external embedding; `--view_mode {mean,fixed2,random2}` and
`--late_alpha` control the image-view and geometry/vision fusion so that the
embeddings match the protocol of the corresponding training script.


## Training and Testing


The final console summary reports I2P, P2I, Mean, and the selected epoch. This command trains the downstream model and evaluates it during training; it does not load an existing checkpoint for evaluation only.

### Dataset launch scripts

The prepared code includes launch scripts for all three benchmarks:

| Benchmark | Training entry point | Launch script |
| :--- | :--- | :--- |
| OS-MN40-CMR | `train.py` | `train.sh` |
| OS-MN10-CMR | `train_modelnet10.py` | `train_modelnet10.sh` |
| OS-ABO21-CMR | `train_abo.py` | `train_abo.sh` |


```bash
# OS-MN10-CMR
CUDA_VISIBLE_DEVICES=0 bash train_modelnet10.sh

# OS-MN40-CMR
CUDA_VISIBLE_DEVICES=0 bash train.sh

# OS-ABO21-CMR
CUDA_VISIBLE_DEVICES=0 bash train_abo.sh
```


```bash
python train_modelnet10.py 
python train.py 
python train_abo.py 
```


## Repository Structure

```text
TeDiff/
├── img/                    # Paper and supplementary
├── models/                 # Image and point/depth projection modules
├── losses/                 # Cross-modal and supervised contrastive losses
├── tools/                  # Dataset loaders and feature configuration
├── train.py                # OS-MN40-CMR training and shared evaluation
├── train_modelnet10.py     # OS-MN10-CMR training
├── train_abo.py            # OS-ABO21-CMR training
├── train.sh
├── train_modelnet10.sh
└── train_abo.sh
```



