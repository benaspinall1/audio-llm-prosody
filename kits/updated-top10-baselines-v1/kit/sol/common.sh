#!/bin/bash
# Sourced by every kit job and by submit.sh. Finds (never installs or uploads):
#   PY         python of a mamba env that has torch + transformers with Qwen2.5-Omni
#   DATA_ROOT  folder holding the extracted updated-top10-sol-v1 exports/ (split sha256 checked)
#   HF_HOME    Hugging Face cache with the pinned model snapshots
# Override any of them by exporting ENV_DIR, DATA_ROOT or HF_HOME before running.
KIT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SRC="$KIT_ROOT/src"
USER=${USER:-$(id -un)}
export HF_HOME=${HF_HOME:-/scratch/$USER/hf}
export PYTHONNOUSERSITE=1          # ~/.local packages shadowed the env before (scripts/sol/env.sh)
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
TEST_SPLIT_SHA256=97623c6ce48cb7a44f76867cf01489e7ae69dd382af7e1895b5d4756895388af

declare -A MODEL_ID=([3b]=Qwen/Qwen2.5-Omni-3B [7b]=Qwen/Qwen2.5-Omni-7B)
declare -A MODEL_REV=([3b]=f75b40e3da2003cdd6e1829b1f420ca70797c34e [7b]=ae9e1690543ffd5c0221dc27f79834d0294cba00)

find_python() {
    local e
    for e in ${ENV_DIR:-} /scratch/$USER/envs/qwen /scratch/$USER/envs/prosody; do
        [ -x "$e/bin/python" ] || continue
        if "$e/bin/python" -c "import numpy, torch, transformers; from transformers import Qwen2_5OmniThinkerForConditionalGeneration" 2>/dev/null; then
            PY="$e/bin/python"; ENV_DIR="$e"; return 0
        fi
        echo "env $e lacks numpy/torch/transformers with Qwen2.5-Omni; skipped" >&2
    done
    echo "no usable env; set ENV_DIR (scripts/sol/setup_qwen7b.sh creates /scratch/\$USER/envs/qwen)" >&2
    return 1
}

split_ok() {  # $1 = candidate folder
    [ -f "$1/exports/splits/test.json" ] && [ -f "$1/exports/qc/qc_rows.csv" ] &&
        [ "$(sha256sum "$1/exports/splits/test.json" | cut -d' ' -f1)" = "$TEST_SPLIT_SHA256" ]
}

find_data_root() {
    local c
    for c in ${DATA_ROOT:-} /scratch/$USER/updated-top10-sol-v1 /scratch/$USER/updated-top10 \
             /scratch/$USER/audio-llm-prosody /scratch/$USER/alp-updated "$HOME/audio-llm-prosody"; do
        if split_ok "$c"; then DATA_ROOT=$(cd "$c" && pwd); return 0; fi
    done
    while IFS= read -r f; do   # .../exports/splits/test.json -> folder above exports/
        c=$(dirname "$(dirname "$(dirname "$f")")")
        if split_ok "$c"; then DATA_ROOT=$(cd "$c" && pwd); return 0; fi
    done < <(find "/scratch/$USER" -maxdepth 5 -path '*/exports/splits/test.json' 2>/dev/null)
    echo "no folder with the updated-top10-sol-v1 exports/ found (test.json sha256 $TEST_SPLIT_SHA256)." >&2
    echo "Extract exports.tar.gz (do not re-upload; use the copy already on Sol) and export DATA_ROOT=<folder holding exports/>" >&2
    return 1
}

describe_env() {
    echo "kit=$KIT_ROOT env=$ENV_DIR data_root=$DATA_ROOT HF_HOME=$HF_HOME host=$(hostname) job=${SLURM_JOB_ID:-none}"
    "$PY" -c "import sys, torch, transformers, numpy; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(), 'transformers', transformers.__version__, 'numpy', numpy.__version__)"
}
