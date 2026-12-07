#!/usr/bin/env bash
set -euo pipefail

EXP=${EXP:-final_v4}
GPU=${CUDA_VISIBLE_DEVICES:-0}

mkdir -p "logs_${EXP}" "checkpoints_${EXP}"

run_mn10_full() {
    local backbone=$1

    CUDA_VISIBLE_DEVICES=${GPU} python -u train_modelnet10.py \
        --save "./checkpoints_${EXP}/mn10_${backbone}_full" \
        --h5_dir /home/data/openset-data/OS-MN10-CMR \
        --feat_backbone "${backbone}" \
        --batch_size 128 \
        --eval_batch_size 64 \
        --epochs 120 \
        --lr 0.001 \
        --lr_pt 0.001 \
        --lr_step 100 \
        --weight_decay 1e-3 \
        --w_inst_c 1.5 \
        --w_intra 1.0 \
        --train_img_views 2 \
        --eval_img_views 2 \
        --late_alpha 0.5 \
        --diffusion_k 25 \
        --diffusion_lambda 1.0 \
        --diffusion_tau 0.1 \
        --diffusion_steps 5 \
        --cross_diffusion_k 25 \
        --cross_diffusion_beta 1.0 \
        2>&1 | tee "logs_${EXP}/mn10_${backbone}_full.log"
}

for backbone in b16 bigG14; do
    run_mn10_full "${backbone}"
done
