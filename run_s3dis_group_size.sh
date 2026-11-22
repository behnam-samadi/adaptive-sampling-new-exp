
#!/bin/bash

set -o pipefail

# ============================================================
# Configuration
# ============================================================

DATASET="S3DIS"
BACKBONE="PointVector"

B_VALUES=(2 4 8 14 20 24 28)

BASE_ALPHA=0

DGNET_ROOT="/mnt/clientshare/samadi/research/DGNet"

#CHECKPOINT="${DGNET_ROOT}/checkpoints/s3dis_pointnext_l.pth"
#CFG="${DGNET_ROOT}/cfgs/s3dis/pointnext-l.yaml"


CHECKPOINT="${DGNET_ROOT}/checkpoints/s3dis_pointvector.pth"
CFG="${DGNET_ROOT}/cfgs/s3dis/pointvector-l-2.yaml"

MAIN_SCRIPT="${DGNET_ROOT}/script/main_segmentation.sh"

BASE_DIR="${DGNET_ROOT}/experiments/z_order_paper/parameter_sensitivity"
EXPERIMENT_DIR="${BASE_DIR}/${DATASET}/${BACKBONE}"

# ============================================================
# Prepare directories
# ============================================================

mkdir -p "${EXPERIMENT_DIR}/logs"

# ============================================================
# Verify required files
# ============================================================

if [ ! -f "${MAIN_SCRIPT}" ]; then
    echo "ERROR: Main script not found: ${MAIN_SCRIPT}"
    exit 1
fi

if [ ! -f "${CFG}" ]; then
    echo "ERROR: Configuration file not found: ${CFG}"
    exit 1
fi

if [ ! -f "${CHECKPOINT}" ]; then
    echo "ERROR: Checkpoint not found: ${CHECKPOINT}"
    exit 1
fi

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

FAILED_B=()

for B in "${B_VALUES[@]}"; do

    # Alpha = BASE_ALPHA / (B / 2)
    ALPHA=$(awk -v a="${BASE_ALPHA}" -v b="${B}" \
        'BEGIN { printf "%.6f", a / (b / 2) }')

    LOG_FILE="${EXPERIMENT_DIR}/logs/${BACKBONE}_z_order_alpha_${ALPHA}_B_${B}.txt"

    echo ""
    echo "============================================================"
    echo "Running ${DATASET} ${BACKBONE}"
    echo "B=${B} | Alpha=${ALPHA}"
    echo "Log: ${LOG_FILE}"
    echo "============================================================"

    CUDA_VISIBLE_DEVICES=3 bash "${MAIN_SCRIPT}" \
        "${CFG}" \
        wandb.use_wandb=False \
        b_val="${B}" \
        mode=test \
        --pretrained_path "${CHECKPOINT}" \
        --alpha "${ALPHA}" \
        --sampling z_order \
        2>&1 | tee "${LOG_FILE}"

    STATUS=${PIPESTATUS[0]}

    if [ "${STATUS}" -ne 0 ]; then
        echo "ERROR: Experiment failed for B=${B} (exit code ${STATUS})"
        echo "See log: ${LOG_FILE}"
        FAILED_B+=("${B}")
    else
        echo "Finished successfully: B=${B}, alpha=${ALPHA}"
    fi

done

# ============================================================
# Final summary
# ============================================================

echo ""
echo "============================================================"
echo "S3DIS experiments finished."
echo "============================================================"

if [ ${#FAILED_B[@]} -gt 0 ]; then
    echo "Failed B values: ${FAILED_B[*]}"
else
    echo "All experiments completed successfully."
fi





exit 0

#!/bin/bash

set -o pipefail

# ============================================================
# Configuration
# ============================================================

DATASET="S3DIS"
BACKBONE="PointVector"

B_VALUES=(2 4 8 14 20 24 28)

BASE_ALPHA=0.2

DGNET_ROOT="/mnt/clientshare/samadi/research/DGNet"

#CHECKPOINT="${DGNET_ROOT}/checkpoints/s3dis_pointnext_l.pth"
#CFG="${DGNET_ROOT}/cfgs/s3dis/pointnext-l.yaml"


CHECKPOINT="${DGNET_ROOT}/checkpoints/s3dis_pointvector.pth"
CFG="${DGNET_ROOT}/cfgs/s3dis/pointvector-l-2.yaml"

MAIN_SCRIPT="${DGNET_ROOT}/script/main_segmentation.sh"

BASE_DIR="${DGNET_ROOT}/experiments/z_order_paper/parameter_sensitivity"
EXPERIMENT_DIR="${BASE_DIR}/${DATASET}/${BACKBONE}"

# ============================================================
# Prepare directories
# ============================================================

mkdir -p "${EXPERIMENT_DIR}/logs"

# ============================================================
# Verify required files
# ============================================================

if [ ! -f "${MAIN_SCRIPT}" ]; then
    echo "ERROR: Main script not found: ${MAIN_SCRIPT}"
    exit 1
fi

if [ ! -f "${CFG}" ]; then
    echo "ERROR: Configuration file not found: ${CFG}"
    exit 1
fi

if [ ! -f "${CHECKPOINT}" ]; then
    echo "ERROR: Checkpoint not found: ${CHECKPOINT}"
    exit 1
fi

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

FAILED_B=()

for B in "${B_VALUES[@]}"; do

    # Alpha = BASE_ALPHA / (B / 2)
    ALPHA=$(awk -v a="${BASE_ALPHA}" -v b="${B}" \
        'BEGIN { printf "%.6f", a / (b / 2) }')

    LOG_FILE="${EXPERIMENT_DIR}/logs/${BACKBONE}_z_order_alpha_${ALPHA}_B_${B}.txt"

    echo ""
    echo "============================================================"
    echo "Running ${DATASET} ${BACKBONE}"
    echo "B=${B} | Alpha=${ALPHA}"
    echo "Log: ${LOG_FILE}"
    echo "============================================================"

    CUDA_VISIBLE_DEVICES=3 bash "${MAIN_SCRIPT}" \
        "${CFG}" \
        wandb.use_wandb=False \
        b_val="${B}" \
        mode=test \
        --pretrained_path "${CHECKPOINT}" \
        --alpha "${ALPHA}" \
        --sampling z_order \
        2>&1 | tee "${LOG_FILE}"

    STATUS=${PIPESTATUS[0]}

    if [ "${STATUS}" -ne 0 ]; then
        echo "ERROR: Experiment failed for B=${B} (exit code ${STATUS})"
        echo "See log: ${LOG_FILE}"
        FAILED_B+=("${B}")
    else
        echo "Finished successfully: B=${B}, alpha=${ALPHA}"
    fi

done

# ============================================================
# Final summary
# ============================================================

echo ""
echo "============================================================"
echo "S3DIS experiments finished."
echo "============================================================"

if [ ${#FAILED_B[@]} -gt 0 ]; then
    echo "Failed B values: ${FAILED_B[*]}"
else
    echo "All experiments completed successfully."
fi










#!/bin/bash

set -o pipefail

# ============================================================
# Configuration
# ============================================================

DATASET="S3DIS"
BACKBONE="PointVector"

B_VALUES=(2 4 8 14 20 24 28)

BASE_ALPHA=0.07

DGNET_ROOT="/mnt/clientshare/samadi/research/DGNet"

#CHECKPOINT="${DGNET_ROOT}/checkpoints/s3dis_pointnext_l.pth"
#CFG="${DGNET_ROOT}/cfgs/s3dis/pointnext-l.yaml"


CHECKPOINT="${DGNET_ROOT}/checkpoints/s3dis_pointvector.pth"
CFG="${DGNET_ROOT}/cfgs/s3dis/pointvector-l-2.yaml"

MAIN_SCRIPT="${DGNET_ROOT}/script/main_segmentation.sh"

BASE_DIR="${DGNET_ROOT}/experiments/z_order_paper/parameter_sensitivity"
EXPERIMENT_DIR="${BASE_DIR}/${DATASET}/${BACKBONE}"

# ============================================================
# Prepare directories
# ============================================================

mkdir -p "${EXPERIMENT_DIR}/logs"

# ============================================================
# Verify required files
# ============================================================

if [ ! -f "${MAIN_SCRIPT}" ]; then
    echo "ERROR: Main script not found: ${MAIN_SCRIPT}"
    exit 1
fi

if [ ! -f "${CFG}" ]; then
    echo "ERROR: Configuration file not found: ${CFG}"
    exit 1
fi

if [ ! -f "${CHECKPOINT}" ]; then
    echo "ERROR: Checkpoint not found: ${CHECKPOINT}"
    exit 1
fi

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

FAILED_B=()

for B in "${B_VALUES[@]}"; do

    # Alpha = BASE_ALPHA / (B / 2)
    ALPHA=$(awk -v a="${BASE_ALPHA}" -v b="${B}" \
        'BEGIN { printf "%.6f", a / (b / 2) }')

    LOG_FILE="${EXPERIMENT_DIR}/logs/${BACKBONE}_z_order_alpha_${ALPHA}_B_${B}.txt"

    echo ""
    echo "============================================================"
    echo "Running ${DATASET} ${BACKBONE}"
    echo "B=${B} | Alpha=${ALPHA}"
    echo "Log: ${LOG_FILE}"
    echo "============================================================"

    CUDA_VISIBLE_DEVICES=3 bash "${MAIN_SCRIPT}" \
        "${CFG}" \
        wandb.use_wandb=False \
        b_val="${B}" \
        mode=test \
        --pretrained_path "${CHECKPOINT}" \
        --alpha "${ALPHA}" \
        --sampling z_order \
        2>&1 | tee "${LOG_FILE}"

    STATUS=${PIPESTATUS[0]}

    if [ "${STATUS}" -ne 0 ]; then
        echo "ERROR: Experiment failed for B=${B} (exit code ${STATUS})"
        echo "See log: ${LOG_FILE}"
        FAILED_B+=("${B}")
    else
        echo "Finished successfully: B=${B}, alpha=${ALPHA}"
    fi

done

# ============================================================
# Final summary
# ============================================================

echo ""
echo "============================================================"
echo "S3DIS experiments finished."
echo "============================================================"

if [ ${#FAILED_B[@]} -gt 0 ]; then
    echo "Failed B values: ${FAILED_B[*]}"
else
    echo "All experiments completed successfully."
fi







exit 0
#!/bin/bash

set -o pipefail

# ============================================================
# Configuration
# ============================================================

DATASET="S3DIS"
BACKBONE="PointNext"

B_VALUES=(2 4 8 14 20 24 28)

ALPHA=0

DGNET_ROOT="/mnt/clientshare/samadi/research/DGNet"

CHECKPOINT="${DGNET_ROOT}/checkpoints/s3dis_pointnext_l.pth"
CFG="${DGNET_ROOT}/cfgs/s3dis/pointnext-l.yaml"
MAIN_SCRIPT="${DGNET_ROOT}/script/main_segmentation.sh"

BASE_DIR="${DGNET_ROOT}/experiments/z_order_paper/parameter_sensitivity"
EXPERIMENT_DIR="${BASE_DIR}/${DATASET}/${BACKBONE}"

# ============================================================
# Prepare directories
# ============================================================

mkdir -p "${EXPERIMENT_DIR}/logs"

# ============================================================
# Verify required files
# ============================================================

if [ ! -f "${MAIN_SCRIPT}" ]; then
    echo "ERROR: Main script not found: ${MAIN_SCRIPT}"
    exit 1
fi

if [ ! -f "${CFG}" ]; then
    echo "ERROR: Configuration file not found: ${CFG}"
    exit 1
fi

if [ ! -f "${CHECKPOINT}" ]; then
    echo "ERROR: Checkpoint not found: ${CHECKPOINT}"
    exit 1
fi

echo "============================================================"
echo "Dataset: ${DATASET}"
echo "Backbone: ${BACKBONE}"
echo "Alpha: ${ALPHA}"
echo "B values: ${B_VALUES[*]}"
echo "Output: ${EXPERIMENT_DIR}"
echo "============================================================"

# ============================================================
# Run experiments
# ============================================================

FAILED_B=()

for B in "${B_VALUES[@]}"; do

    LOG_FILE="${EXPERIMENT_DIR}/logs/${BACKBONE}_z_order_alpha_${ALPHA}_B_${B}.txt"

    echo ""
    echo "============================================================"
    echo "Running ${DATASET} ${BACKBONE} with B=${B}"
    echo "Log: ${LOG_FILE}"
    echo "============================================================"

    CUDA_VISIBLE_DEVICES=3 bash "${MAIN_SCRIPT}" \
        "${CFG}" \
        wandb.use_wandb=False \
        b_val="${B}" \
        mode=test \
        --pretrained_path "${CHECKPOINT}" \
        --alpha "${ALPHA}" \
        --sampling z_order \
        2>&1 | tee "${LOG_FILE}"

    STATUS=${PIPESTATUS[0]}

    if [ "${STATUS}" -ne 0 ]; then
        echo "ERROR: Experiment failed for B=${B} (exit code ${STATUS})"
        echo "See log: ${LOG_FILE}"
        FAILED_B+=("${B}")
    else
        echo "Finished successfully: B=${B}"
    fi

done

# ============================================================
# Final summary
# ============================================================

echo ""
echo "============================================================"
echo "S3DIS experiments finished."
echo "============================================================"

if [ ${#FAILED_B[@]} -gt 0 ]; then
    echo "Failed B values: ${FAILED_B[*]}"
else
    echo "All experiments completed successfully."
fi
