
#!/bin/bash

set -o pipefail

# ============================================================
# General settings
# ============================================================

GPU=3

ROOT="/mnt/clientshare/samadi/research/DGNet"
OUTPUT_ROOT="${ROOT}/experiments/z_order_paper/main_table"

# ============================================================
# Run one experiment
# ============================================================

run_experiment() {
    local DATASET="$1"
    local BACKBONE="$2"
    local CHECKPOINT="$3"
    local CFG="$4"
    local B="$5"
    local SAMPLING="$6"
    local ALPHA="$7"

    # Experiment name
    if [ "$SAMPLING" = "z_order" ]; then
        RUN_NAME="z_order_alpha_${ALPHA//./}"
    else
        RUN_NAME="$SAMPLING"
    fi

    EXPERIMENT_DIR="${OUTPUT_ROOT}/${DATASET}/${BACKBONE}"
    DETAILS_DIR="${EXPERIMENT_DIR}/details/${RUN_NAME}"
    LOG_DIR="${EXPERIMENT_DIR}/logs"

    # Create output directories
    mkdir -p "$DETAILS_DIR" "$LOG_DIR"

    echo ""
    echo "============================================================"
    echo "Dataset:   $DATASET"
    echo "Backbone:  $BACKBONE"
    echo "Sampling:  $SAMPLING"
    echo "Alpha:     ${ALPHA:-N/A}"
    echo "============================================================"

    # Build command
    CMD=(
        bash script/main_segmentation.sh
        "$CFG"
        wandb.use_wandb=False
        "b_val=$B"
        mode=test
        --pretrained_path "$CHECKPOINT"
        --sampling "$SAMPLING"
        --experiment_folder "$DETAILS_DIR"
    )

    # Alpha is only needed for Z-order sampling
    if [ "$SAMPLING" = "z_order" ]; then
        CMD+=(--alpha "$ALPHA")
    fi

    # Execute and save log
    CUDA_VISIBLE_DEVICES="$GPU" "${CMD[@]}" \
        2>&1 | tee "${LOG_DIR}/${RUN_NAME}.log"

    if [ $? -ne 0 ]; then
        echo "ERROR: $DATASET / $BACKBONE / $RUN_NAME failed!"
        return 1
    fi
}

# ============================================================
# Run all four sampling methods for one configuration
# ============================================================

run_all() {
    local DATASET="$1"
    local BACKBONE="$2"
    local CHECKPOINT="$3"
    local CFG="$4"

    if [ "$DATASET" = "S3DIS" ]; then
        B=14
    elif [ "$DATASET" = "ScanNet" ]; then
        B=2
    else
        echo "Unknown dataset: $DATASET"
        return 1
    fi

    run_experiment "$DATASET" "$BACKBONE" "$CHECKPOINT" "$CFG" "$B" voxel_based "" || return 1
    run_experiment "$DATASET" "$BACKBONE" "$CHECKPOINT" "$CFG" "$B" kd_tree "" || return 1
    run_experiment "$DATASET" "$BACKBONE" "$CHECKPOINT" "$CFG" "$B" z_order 0 || return 1
    run_experiment "$DATASET" "$BACKBONE" "$CHECKPOINT" "$CFG" "$B" z_order 0.05 || return 1
}

# ============================================================
# Configurations
# ============================================================

# S3DIS - PointNext
run_all \
    S3DIS \
    PointNext \
    "${ROOT}/checkpoints/s3dis_pointnext_l.pth" \
    "${ROOT}/cfgs/s3dis/pointnext-l.yaml" || exit 1

# S3DIS - PointVector
run_all \
    S3DIS \
    PointVector \
    "${ROOT}/checkpoints/s3dis_pointvector.pth" \
    "${ROOT}/cfgs/s3dis/pointvector-l-2.yaml" || exit 1

# ScanNet - PointNext
run_all \
    ScanNet \
    PointNext \
    "${ROOT}/checkpoints/scannet_pointnext_63acc.pth" \
    "${ROOT}/cfgs/scannet/pointnext-l-1.yaml" || exit 1

echo ""
echo "============================================================"
echo "All experiments completed successfully!"
echo "============================================================"
