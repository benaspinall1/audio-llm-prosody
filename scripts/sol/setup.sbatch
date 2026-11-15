#!/bin/bash
# One-time setup on ASU Sol, as a CPU batch job: environment, model weights, audio, clips,
# split files, and the prosody variants. Every step skips work that is already done,
# so it is safe to resubmit if it hits the time limit.
# Submit from the repository root (normally through scripts/sol/submit.sh):
#   mkdir -p logs && sbatch scripts/sol/setup.sbatch
#SBATCH --job-name=prosody-setup
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=0-04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

ENV_DIR=${ENV_DIR:-/scratch/$USER/envs/prosody}
export HF_HOME=${HF_HOME:-/scratch/$USER/hf}
MODEL_ID=Qwen/Qwen2.5-Omni-3B
REVISION=f75b40e3da2003cdd6e1829b1f420ca70797c34e   # same pin as baselines/qwen_backend.py
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}

echo "== environment ($ENV_DIR)"
module load mamba/latest
if [ ! -d "$ENV_DIR" ]; then
    mamba create -y -p "$ENV_DIR" python=3.12
fi
source activate "$ENV_DIR"
python -c "import torch" 2>/dev/null || pip install torch torchvision --index-url "$TORCH_INDEX"
pip install -q -r finetune/requirements-sol.txt
python -c "import torch, transformers, peft, parselmouth; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__)"

echo "== model weights ($HF_HOME)"
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL_ID', revision='$REVISION'))"

echo "== HCRC Map Task recordings (all 128, several GB)"
# Kept on disk so the clip export below does not fetch and delete each recording per word.
python -m hcrc.download_maptask --all

echo "== clips for the top 10 short phrases, then the split files"
python -c "from data_loader import DataLoader; print(DataLoader().download_all(top_n=10), 'new clips')"
python -c "from data_writer import DataWriter; print({k: v['count'] for k, v in DataWriter().write_instance_splits().items()})"

echo "== prosody: speaker stats, pitch-flattened and pitch-transplanted variants"
python -m finetune.prepare --workers "${SLURM_CPUS_PER_TASK:-8}"

echo "Setup done."
