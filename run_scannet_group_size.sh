
#!/bin/bash

set -o pipefail

# ============================================================
# Configuration
# ============================================================

DATASET="ScanNet"
BACKBONE="PointNetpp"

B_VALUES=(2 4 8)

BASE_ALPHA=0.2

CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/pointne++_scannet_47.pth"
CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/scannet/pointnet++.yaml"
# CHECKPOINT="/mnt/clientshare/samadi/research/DGNet/checkpoints/scannet_pointnext_63acc.pth"
# CFG="/mnt/clientshare/samadi/research/DGNet/cfgs/scannet/pointnext-l-1.yaml"

BASE_DIR="/mnt/clientshare/samadi/research/DGNet/experiments/z_order_paper/parameter_sensitivity"

EXPERIMENT_DIR="${BASE_DIR}/${DATASET}/${BACKBONE}"

# ============================================================
# Prepare directories
# ============================================================

mkdir -p "${EXPERIMENT_DIR}/logs"
mkdir -p "${EXPERIMENT_DIR}/details"

echo "============================================================"
echo "Dataset: ${DATASET}"
echo "Backbone: ${BACKBONE}"
echo "Base alpha: ${BASE_ALPHA}"
echo "B values: ${B_VALUES[*]}"
echo "Output: ${EXPERIMENT_DIR}"
echo "============================================================"

# ============================================================
# Run experiments
# ============================================================

for B in "${B_VALUES[@]}"; do

    # Alpha = BASE_ALPHA / (B / 2)
    ALPHA=$(awk -v a="${BASE_ALPHA}" -v b="${B}" \
        'BEGIN { printf "%.6f", a / (b / 2) }')

    LOG_FILE="${EXPERIMENT_DIR}/logs/${BACKBONE}_z_order_alpha_${ALPHA}_B_${B}.txt"
    DETAILS_DIR="${EXPERIMENT_DIR}/details/B_${B}"

    mkdir -p "${DETAILS_DIR}"

    echo ""
    echo "============================================================"
    echo "Running ${DATASET} ${BACKBONE}"
    echo "B=${B} | Alpha=${ALPHA}"
    echo "Log: ${LOG_FILE}"
    echo "============================================================"

    CUDA_VISIBLE_DEVICES=3 bash script/main_segmentation.sh \
        "${CFG}" \
        wandb.use_wandb=False \
        b_val="${B}" \
        mode=test \
        --pretrained_path "${CHECKPOINT}" \
        --alpha "${ALPHA}" \
        --sampling z_order \
        --experiment_folder "${DETAILS_DIR}" \
        2>&1 | tee "${LOG_FILE}"

    STATUS=${PIPESTATUS[0]}

    if [ "${STATUS}" -ne 0 ]; then
        echo "ERROR: Experiment failed for B=${B} (exit code ${STATUS})"
        echo "See log: ${LOG_FILE}"
    else
        echo "Finished successfully: B=${B}, alpha=${ALPHA}"
    fi

done

echo ""
echo "All ScanNet experiments completed."
