
#!/bin/bash

# Noise Robustness Experiments
# PointNext - Z-Order Sampling

set -o pipefail

BACKBONE="PointNext"
B=20
GPU=3

BASE_DIR="/mnt/clientshare/samadi/research/DGNet"

# --------------------------------------------------
# Dataset-specific experiment configurations
# --------------------------------------------------

DATASETS=("S3DIS" "ScanNet")

S3DIS_NOISE_VALUES=()
ScanNet_NOISE_VALUES=(20 30 50)

SAMPLING_METHODS=("z_order")

# --------------------------------------------------
# Run experiments
# --------------------------------------------------

for DATASET in "${DATASETS[@]}"; do

    case "$DATASET" in
        S3DIS)
            NOISE_VALUES=("${S3DIS_NOISE_VALUES[@]}")
            CHECKPOINT="${BASE_DIR}/checkpoints/s3dis_pointnext_l.pth"
            CFG="${BASE_DIR}/cfgs/s3dis/pointnext-l.yaml"
            ;;
        ScanNet)
            NOISE_VALUES=("${ScanNet_NOISE_VALUES[@]}")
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
            echo "Noise: ${NOISE}"
            echo "Checkpoint: ${CHECKPOINT}"
            echo "=================================================="

            LOG_FILE="${EXPERIMENT_DIR}/${BACKBONE}_${SAMPLING}_B${B}_noise_${NOISE}.txt"

            CUDA_VISIBLE_DEVICES=${GPU} bash script/main_segmentation.sh \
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
                echo "ERROR: ${DATASET}, ${SAMPLING}, noise=${NOISE} (exit code ${STATUS})"
                exit "$STATUS"
            fi

            echo "Finished: ${DATASET}, ${SAMPLING}, noise=${NOISE}"
            echo "Log: ${LOG_FILE}"

        done
    done
done

echo "All requested experiments completed successfully."
