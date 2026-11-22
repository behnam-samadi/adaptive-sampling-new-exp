
#!/bin/bash

# Noise Robustness Experiment
# S3DIS - PointNext

set -o pipefail

DATASET="S3DIS"
BACKBONE="PointNext"

B=20

CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/s3dis_pointnext_l.pth"
CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/s3dis/pointnext-l.yaml"

EXPERIMENT_DIR="/mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/noise_robustness/${DATASET}/${BACKBONE}"

# Create output directories
mkdir -p "${EXPERIMENT_DIR}/details"

# Experiment configurations
NOISE_VALUES=(0 100 200 400)
SAMPLING_METHODS=("voxel_based" "z_order")

for SAMPLING in "${SAMPLING_METHODS[@]}"; do

    for NOISE in "${NOISE_VALUES[@]}"; do

        echo "=================================================="
        echo "Dataset: ${DATASET}"
        echo "Backbone: ${BACKBONE}"
        echo "Sampling: ${SAMPLING}"
        echo "Noise: ${NOISE}"
        echo "=================================================="

        LOG_FILE="${EXPERIMENT_DIR}/${BACKBONE}_${SAMPLING}_B${B}_noise_${NOISE}.txt"

        CUDA_VISIBLE_DEVICES=3 bash script/main_segmentation.sh \
            "$CFG" \
            wandb.use_wandb=False \
            b_val=$B \
            noise_val=$NOISE \
            mode=test \
            --pretrained_path "$CHECKPOINT" \
            --sampling "$SAMPLING" \
            $([ "$SAMPLING" = "z_order" ] && echo "--alpha 0.02") \
            2>&1 | tee "$LOG_FILE"

        STATUS=${PIPESTATUS[0]}

        if [ "$STATUS" -ne 0 ]; then
            echo "ERROR: ${SAMPLING}, noise=${NOISE} (exit code ${STATUS})"
            exit "$STATUS"
        fi

        echo "Finished: ${SAMPLING}, noise=${NOISE}"
        echo "Log: ${LOG_FILE}"

    done
done

echo "All 8 experiments completed successfully."
