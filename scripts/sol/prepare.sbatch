#!/bin/bash
# Fine-tuning setup, as a CPU batch job: Python packages, pinned model weights, and the prosody
# variants (speaker stats, pitch-flattened and pitch-transplanted clips).
# Needs the data from scripts/sol/download_data.sbatch; it stops if the clips are not there.
# Normally submitted by scripts/sol/submit.sh. Every step skips work already done.
# DEMO_ONLY=1 installs only the packages and weights, for running the live demo from a demo kit
# without the full data:  sbatch --export=ALL,DEMO_ONLY=1 scripts/sol/prepare.sbatch
#SBATCH --job-name=prosody-prepare
#SBATCH --partition=htc
#SBATCH --qos=class
#SBATCH --account=class_cse57669240fall2026
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/sol/env.sh
MODEL_ID=Qwen/Qwen2.5-Omni-3B
REVISION=f75b40e3da2003cdd6e1829b1f420ca70797c34e   # same pin as baselines/qwen_backend.py
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}

echo "== data check"
[ -n "${DEMO_ONLY:-}" ] && echo "skipped (DEMO_ONLY)" || python - <<'EOF'
import sys
from data_loader import load_splits
counts = {k: len(v) for k, v in load_splits().items()}
print("split sizes:", counts)
if sum(counts.values()) < 1000:
    sys.exit("The split files only list the checked-in demo clips. "
             "Run scripts/sol/download_data.sbatch first and wait for it to finish.")
EOF

echo "== packages ($ENV_DIR)"
# `python -m pip`, never bare `pip`: on Sol a bare pip can resolve to the read-only mamba module's
# own pip (/packages/apps/mamba/...) instead of this env's.
case "$(command -v python)" in
    "$ENV_DIR"/*) echo "python: $(command -v python)" ;;
    *) echo "the env is not active: python is $(command -v python), expected $ENV_DIR/bin/python" >&2; exit 1 ;;
esac
python -m pip --version >/dev/null 2>&1 || mamba install -y -p "$ENV_DIR" pip
python -c "import torch" 2>/dev/null || python -m pip install torch torchvision --index-url "$TORCH_INDEX"
python -m pip install -q -r finetune/requirements-sol.txt
python -c "import torch, transformers, peft, parselmouth; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__)"

echo "== model weights ($HF_HOME)"
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL_ID', revision='$REVISION'))"

if [ -n "${DEMO_ONLY:-}" ]; then echo "Demo setup done."; exit 0; fi
echo "== prosody: speaker stats, pitch-flattened and pitch-transplanted variants"
python -m finetune.prepare --workers "${SLURM_CPUS_PER_TASK:-8}"
echo "Prepare done."
