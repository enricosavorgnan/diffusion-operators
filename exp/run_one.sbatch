#!/usr/bin/env bash
#SBATCH --job-name=sciml-op
#SBATCH --partition=GENOA
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=exp/logs/%x_%j.out
#SBATCH --error=exp/logs/%x_%j.err

set -euo pipefail

CFG="${1:?Usage: sbatch exp/run_one.sbatch <path/to/config.yaml>}"

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p exp/logs

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MPLBACKEND="Agg"

if [ -z "${PYTHON:-}" ]; then
    if [ -x ".venv/bin/python" ]; then
        PYTHON=".venv/bin/python"
    else
        PYTHON="python3"
    fi
fi

echo "============================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Job ${SLURM_JOB_ID:-local} on $(hostname) | CPUs: ${OMP_NUM_THREADS} | Config: ${CFG}"
echo "============================================================"

"${PYTHON}" -m src.main --config "${CFG}"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Completed ${CFG}"
