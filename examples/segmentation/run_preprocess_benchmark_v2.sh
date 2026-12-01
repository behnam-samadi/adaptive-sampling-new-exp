#!/usr/bin/env bash
#SBATCH --job-name=preprocess_benchmark
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --time=10:00:00
#SBATCH --output=preprocess_benchmark.%j.out
#SBATCH --error=preprocess_benchmark.%j.err

set -euo pipefail

ROOT="/mnt/clientshare/samadi/research/DGNet"
SEG_DIR="${ROOT}/examples/segmentation"

# These paths are taken from the user's noise-robustness experiment script.
S3DIS_CFG="${ROOT}/cfgs/s3dis/pointnext-l.yaml"
SCANNET_CFG="${ROOT}/cfgs/scannet/pointnext-l.yaml"

OUTPUT_ROOT="${ROOT}/experiments/preprocess_benchmark"

# Match the environment setup in script/main_segmentation.sh.
# CUDA is loaded only to keep the same runtime environment as the project;
# this benchmark does not request or use a GPU.
if ! command -v module >/dev/null 2>&1 && [ -f /etc/profile.d/modules.sh ]; then
    source /etc/profile.d/modules.sh
fi
if command -v module >/dev/null 2>&1; then
    module load cuda/11.1.1
    module load gcc
fi



export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}"

# Run from the directory containing main.py so that the benchmark can import it.
cd "${SEG_DIR}"

# Check paths before starting the potentially long benchmark.
for CFG in "${S3DIS_CFG}" "${SCANNET_CFG}"; do
    if [ ! -f "${CFG}" ]; then
        echo "ERROR: Configuration file not found: ${CFG}" >&2
        exit 1
    fi
done

METHODS=(voxel_based kd_tree z_order)
REPEATS=3
NUM_THREADS="${SLURM_CPUS_PER_TASK:-6}"

echo "Python: $(which python)"
python --version
echo "Preprocessing benchmark uses CPU only; no GPU is requested."

echo
echo "==================== S3DIS ===================="
python preprocess_benchmark.py \
    --dataset S3DIS \
    --cfg "${S3DIS_CFG}" \
    --methods "${METHODS[@]}" \
    --bucket-size 14 \
    --alpha 0 \
    --noise-points 0 \
    --repeats "${REPEATS}" \
    --num-threads "${NUM_THREADS}" \
    --output-dir "${OUTPUT_ROOT}/S3DIS"

echo
echo "==================== ScanNet ===================="
python preprocess_benchmark.py \
    --dataset ScanNet \
    --cfg "${SCANNET_CFG}" \
    --methods "${METHODS[@]}" \
    --bucket-size 2 \
    --alpha 0 \
    --noise-points 0 \
    --repeats "${REPEATS}" \
    --num-threads "${NUM_THREADS}" \
    --output-dir "${OUTPUT_ROOT}/ScanNet"

echo
echo "Benchmark finished."
echo "Results: ${OUTPUT_ROOT}"