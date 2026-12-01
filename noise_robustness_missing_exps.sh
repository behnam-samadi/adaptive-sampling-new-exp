
#!/bin/bash

# Noise Robustness Experiments
# PointNext - Voxel-based vs Z-Order Sampling

set -o pipefail

BACKBONE="PointNext"
GPU=3

BASE_DIR="/mnt/clientshare/samadi/research/DGNet"

# --------------------------------------------------
# Dataset-specific experiment configurations
# --------------------------------------------------

DATASETS=("ScanNet")

# S3DIS configuration
S3DIS_NOISE_VALUES=(400)
S3DIS_B=20
S3DIS_ALPHA=0.02

# ScanNet configuration
ScanNet_NOISE_VALUES=(20 30 50)
ScanNet_B=2
ScanNet_ALPHA=0.2

SAMPLING_METHODS=("voxel_based" "z_order")

# --------------------------------------------------
# Run experiments
# --------------------------------------------------

for DATASET in "${DATASETS[@]}"; do

    case "$DATASET" in
        S3DIS)
            NOISE_VALUES=("${S3DIS_NOISE_VALUES[@]}")
            B=$S3DIS_B
            ALPHA=$S3DIS_ALPHA
            CHECKPOINT="${BASE_DIR}/checkpoints/s3dis_pointnext_l.pth"
            CFG="${BASE_DIR}/cfgs/s3dis/pointnext-l.yaml"
            ;;
        ScanNet)
            NOISE_VALUES=("${ScanNet_NOISE_VALUES[@]}")
            B=$ScanNet_B
            ALPHA=$ScanNet_ALPHA
            CHECKPOINT="${BASE_DIR}/checkpoints/scannet_pointnext_63acc.pth"
            CFG="${BASE_DIR}/cfgs/scannet/pointnext-l.yaml"
            ;;
        *)
            echo "Unknown dataset: $DATASET"
            exit 1
            ;;
    esac

    EXPERIMENT_DIR="${BASE_DIR}/experiments/z_order_paper/noise_robustness/${DATASET}/${BACKBONE}"

    mkdir -p "${EXPERIMENT_DIR}/details"

    # Check required files
    if [ ! -f "$CHECKPOINT" ]; then
        echo "ERROR: Checkpoint not found: $CHECKPOINT"
        exit 1
    fi

    if [ ! -f "$CFG" ]; then
        echo "ERROR: Configuration not found: $CFG"
        exit 1
    fi

    for SAMPLING in "${SAMPLING_METHODS[@]}"; do

        for NOISE in "${NOISE_VALUES[@]}"; do

            echo "=================================================="
            echo "Dataset: ${DATASET}"
            echo "Backbone: ${BACKBONE}"
            echo "Sampling: ${SAMPLING}"
            echo "Group size (B): ${B}"
            echo "Alpha: ${ALPHA}"
            echo "Noise: ${NOISE}"
            echo "Checkpoint: ${CHECKPOINT}"
            echo "=================================================="

            LOG_FILE="${EXPERIMENT_DIR}/${BACKBONE}_${SAMPLING}_B${B}_noise_${NOISE}.txt"

            if [ "$SAMPLING" = "z_order" ]; then
                ALPHA_ARGS=(--alpha "$ALPHA")
            else
                ALPHA_ARGS=()
            fi

            CUDA_VISIBLE_DEVICES=${GPU} bash script/main_segmentation.sh \
                "$CFG" \
                wandb.use_wandb=False \
                b_val=$B \
                noise_val=$NOISE \
                mode=test \
                --pretrained_path "$CHECKPOINT" \
                --sampling "$SAMPLING" \
                "${ALPHA_ARGS[@]}" \
                2>&1 | tee "$LOG_FILE"

            STATUS=${PIPESTATUS[0]}

            if [ "$STATUS" -ne 0 ]; then
                echo "ERROR: ${DATASET}, ${SAMPLING}, noise=${NOISE} (exit code ${STATUS})"
                exit "$STATUS"
            fi

            echo "Finished: ${DATASET}, ${SAMPLING}, noise=${NOISE}"
            echo "Log: ${LOG_FILE}"

        done
    done
done

echo "All requested experiments completed successfully."
