#!/usr/bin/env bash
# Submit one SLURM job per (system, model) using exp/run_one.sbatch.
# Usage:
#   bash exp/submit_all.sh              # submit burgers, kuramoto, and kdv
#   bash exp/submit_all.sh kdv          # submit only kdv
#   bash exp/submit_all.sh kuramoto     # submit only kuramoto
#   bash exp/submit_all.sh burgers      # submit only burgers

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p exp/logs

if [ "$#" -gt 0 ]; then
    SYSTEMS=("$@")
else
    SYSTEMS=("burgers" "kuramoto" "kdv")
fi

# ROM_MODELS=("rom" "nirom" "autoencoder_rom")
NO_MODELS=("fno" "deeponet" "unet" "fno_refiner" "deeponet_refiner" "unet_refiner")

submit_job() {
    local name="$1"
    local cfg="$2"
    local dep="${3:-}"
    local cmd=(sbatch --parsable --job-name="${name}")
    if [ -n "${dep}" ]; then
        cmd+=(--dependency="afterok:${dep}")
    fi
    cmd+=(exp/run_one.sbatch "${cfg}")
    local raw_jid
    raw_jid="$("${cmd[@]}")"
    echo "${raw_jid%%;*}"
}

for sys in "${SYSTEMS[@]}"; do
    echo "=== Submitting ${sys} ==="
    all_jids=()

    # 1. ROM models (if base dataset is missing, run rom first to generate cache safely)
    base_data="exp/${sys}/data/${sys}_dataset.npz"
    rom_dep=""
    for mdl in "${ROM_MODELS[@]}"; do
        cfg="exp/${sys}/${mdl}/config.yaml"
        jid="$(submit_job "${sys}_${mdl}" "${cfg}" "${rom_dep}")"
        echo "  ${sys}/${mdl} -> job ${jid}${rom_dep:+ (after ${rom_dep})}"
        all_jids+=("${jid}")
        if [ "${mdl}" = "rom" ] && [ ! -f "${base_data}" ]; then
            rom_dep="${jid}"
        fi
    done

    # 2. Neural Operator & Refiner models (avoid concurrent cache write if dataset is missing)
    if [ "${sys}" = "kuramoto" ] || [ "${sys}" = "kdv" ]; then
        no_data="exp/${sys}/data/${sys}_dataset_176.npz"
        no_dep=""
    else
        no_data="${base_data}"
        no_dep="${rom_dep}"
    fi

    for mdl in "${NO_MODELS[@]}"; do
        cfg="exp/${sys}/${mdl}/config.yaml"
        jid="$(submit_job "${sys}_${mdl}" "${cfg}" "${no_dep}")"
        echo "  ${sys}/${mdl} -> job ${jid}${no_dep:+ (after ${no_dep})}"
        all_jids+=("${jid}")
        if [ "${mdl}" = "fno" ] && [ ! -f "${no_data}" ] && [ -z "${no_dep}" ]; then
            no_dep="${jid}"
        fi
    done

    # 3. Compare job waits for all model jobs of this system
    dep_list="$(IFS=:; echo "${all_jids[*]}")"
    cmp_cfg="exp/${sys}/compare/config.yaml"
    cmp_jid="$(submit_job "${sys}_compare" "${cmp_cfg}" "${dep_list}")"
    echo "  ${sys}/compare -> job ${cmp_jid} (afterok:${dep_list})"
done
