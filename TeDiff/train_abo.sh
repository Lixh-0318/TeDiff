#!/usr/bin/env bash
set -euo pipefail

EXP=${EXP:-final_v4}
GPU=${CUDA_VISIBLE_DEVICES:-0}

mkdir -p "logs_${EXP}" "checkpoints_${EXP}"

run_abo_full() {
    local backbone=$1

    CUDA_VISIBLE_DEVICES=${GPU} python -u train_abo.py \
        --save "./checkpoints_${EXP}/abo_${backbone}_full" \
        --dataset_root /home/data/openset-data/OS-ABO-CMR \
        --metadata /home/data/openset-data/OS-ABO-CMR/abo_data_with_category.json \
        --h5_train /home/data/openset-data/OS-ABO-CMR/raw/points/abo_train.h5 \
        --h5_test /home/data/openset-data/OS-ABO-CMR/raw/points/abo_test.h5 \
        --partition_mode core_pool \
        --feat_backbone "${backbone}" \
        --batch_size 128 \
        --eval_batch_size 64 \
        --epochs 120 \
        --lr 0.001 \
        --lr_pt 0.001 \
        --lr_step 100 \
        --weight_decay 1e-3 \
        --w_inst_c 0.05 \
        --w_intra 0.05 \
        # NOTE: Appendix B of the paper reports lambda = 0.05 for OS-ABO21-CMR
        # (L = L_intra + 0.05 * L_cross).  These two flags give a 1:1 ratio, so
        # they do not implement that lambda; use --lambda_cross 0.05 to train
        # with the formulation of Eq. (5) (see README, "Loss definitions and
        # the paper's lambda").
        --train_img_views 2 \
        --eval_img_views 2 \
        --late_alpha 0.5 \
        --diffusion_k 25 \
        --diffusion_lambda 1.0 \
        --diffusion_tau 0.1 \
        --diffusion_steps 5 \
        --cross_diffusion_k 25 \
        --cross_diffusion_beta 1.0 \
        2>&1 | tee "logs_${EXP}/abo_${backbone}_full.log"
}

for backbone in b16 bigG14; do
    run_abo_full "${backbone}"
done
