#!/usr/bin/env bash
#SBATCH --job-name=sciml-operators
#SBATCH --partition=GENOA
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=exp/logs/%x_%j.out
#SBATCH --error=exp/logs/%x_%j.err

set -euo pipefail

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

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) | CPUs: ${OMP_NUM_THREADS} | Python: ${PYTHON}"

# Ordered per system: ROM generates & caches each system's dataset first, then all models, then compare
# SYSTEMS=("burgers" "kuramoto")
SYSTEMS=("kuramoto")
# MODELS=("rom" "nirom" "autoencoder_rom" "fno" "deeponet" "unet" "fno_refiner" "deeponet_refiner" "unet_refiner" "compare")
MODELS=( "fno" "deeponet" "unet" "fno_refiner" "deeponet_refiner" "unet_refiner" "compare")
for sys in "${SYSTEMS[@]}"; do
    for mdl in "${MODELS[@]}"; do
        cfg="exp/${sys}/${mdl}/config.yaml"
        echo "============================================================"
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running ${cfg}"
        echo "============================================================"
        "${PYTHON}" -m src.main --config "${cfg}"
    done
done

echo "[$(date '+%Y-%m-%d %H:%M:%S')] All Burgers & Kuramoto experiments completed."
