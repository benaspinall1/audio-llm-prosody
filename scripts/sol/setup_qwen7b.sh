#!/bin/bash
# One-time setup on ASU Sol for the Qwen2.5-Omni-7B baseline.
# Run it from the repository root on a GPU compute node, not a login node:
#   ACCT=$(sacctmgr -nP show assoc user=$USER format=account | grep cse576)
#   interactive -p public -q class -A "$ACCT" -G a100:1 -t 0-2
#   bash scripts/sol/setup_qwen7b.sh
#
# It downloads everything it needs (packages, model weights, HCRC audio), so nothing
# has to be uploaded. On a rerun, weights and audio already present are not downloaded again.
set -euo pipefail

ENV_DIR=${ENV_DIR:-/scratch/$USER/envs/qwen}
export HF_HOME=${HF_HOME:-/scratch/$USER/hf}
MODEL_ID=Qwen/Qwen2.5-Omni-7B
REVISION=ae9e1690543ffd5c0221dc27f79834d0294cba00
# Pick the PyTorch wheel index that the driver supports (see the CUDA version in nvidia-smi).
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}

nvidia-smi
mkdir -p logs runs   # Slurm needs logs/ to exist before the job starts

module load mamba/latest
if [ ! -d "$ENV_DIR" ]; then
    mamba create -y -p "$ENV_DIR" python=3.12
fi
source activate "$ENV_DIR"

# requirements-qwen.txt pins a Windows cu130 torch build, so torch is installed separately here.
pip install torch torchvision --index-url "$TORCH_INDEX"
pip install transformers==5.20.2 accelerate==1.12.0 pillow numpy huggingface_hub \
    scikit-learn matplotlib
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# The backend loads with local_files_only=True, so the weights (~22 GB) are fetched now.
python -c "from huggingface_hub import snapshot_download; \
print(snapshot_download('$MODEL_ID', revision='$REVISION'))"

# Clips for the top 10 short phrases (~8,353 instances), then the split files.
# Audio: all 128 HCRC dialogue recordings (several GB) from the corpus site.
if [ -z "$(ls hcrcmaptask.nxtformatv2-1/maptaskv2-1/Data/signals/*.mix.wav 2>/dev/null)" ]; then
    python -m hcrc.download_maptask --all
fi
python -c "from data_loader import DataLoader; DataLoader().download_all(top_n=10)"
python -c "from data_writer import DataWriter; DataWriter().write_instance_splits()"

echo "Setup done. Smoke test:  LIMIT=20 sbatch scripts/sol/run_qwen7b.sbatch"
