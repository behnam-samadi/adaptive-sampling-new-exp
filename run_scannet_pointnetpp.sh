#!/bin/bash

set -o pipefail

### ScanNet PointNet++

DATASET="ScanNet"
BACKBONE="PointNet++"

B=2

CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/pointne++_scannet_47.pth"
CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/scannet/pointnet++.yaml"

EXPERIMENT_DIR="/mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/main_table/${DATASET}/${BACKBONE}"

# Check checkpoint and configuration
if [ ! -f "$CHECKPOINT" ]; then
    echo "Checkpoint not found: $CHECKPOINT"
    exit 1
fi

if [ ! -f "$CFG" ]; then
    echo "Configuration not found: $CFG"
    exit 1
fi

# Sampling methods
METHODS=("voxel_based" "kd_tree" "z_order_alpha_0" "z_order_alpha_005")

# Run all four experiments
for METHOD in "${METHODS[@]}"; do

    echo ""
    echo "=========================================="
    echo "Dataset: $DATASET"
    echo "Backbone: $BACKBONE"
    echo "Sampling: $METHOD"
    echo "=========================================="

    DETAILS_DIR="${EXPERIMENT_DIR}/${METHOD}"
    LOG_FILE="${EXPERIMENT_DIR}/logs/${METHOD}.log"

    # Create directories
    mkdir -p "$DETAILS_DIR"
    mkdir -p "${EXPERIMENT_DIR}/logs"

    # Set sampling arguments
    case "$METHOD" in

        voxel_based)
            SAMPLING="voxel_based"
            ALPHA_ARGS=()
            ;;

        kd_tree)
            SAMPLING="kd_tree"
            ALPHA_ARGS=()
            ;;

        z_order_alpha_0)
            SAMPLING="z_order"
            ALPHA_ARGS=(--alpha 0)
            ;;

        z_order_alpha_005)
            SAMPLING="z_order"
            ALPHA_ARGS=(--alpha 0.05)
            ;;

    esac

    # Run experiment
    CUDA_VISIBLE_DEVICES=3 bash script/main_segmentation.sh "$CFG" wandb.use_wandb=False b_val=$B \
        mode=test --pretrained_path "$CHECKPOINT" \
        --sampling "$SAMPLING" \
        "${ALPHA_ARGS[@]}" \
        --experiment_folder "$DETAILS_DIR" \
        2>&1 | tee "$LOG_FILE"

    STATUS=${PIPESTATUS[0]}

    if [ "$STATUS" -ne 0 ]; then
        echo "ERROR: $METHOD failed with exit code $STATUS"
    else
        echo "SUCCESS: $METHOD completed."
    fi

done

echo ""
echo "=========================================="
echo "All four experiments have been processed."
echo "Results: $EXPERIMENT_DIR"
echo "=========================================="

exit 0
