#!/bin/bash
# Live demo backend: zero-shot Qwen2.5-Omni-3B, E6, E7 and E8 scoring the demo clips (demo/clips.json)
# behind the web page in demo/. Reach it from your laptop with demo/connect.sh.
#   sbatch scripts/sol/demo.sbatch
#   E7=runs/<e7 run>/sft/best E8=runs/<e8 run>/sft/best sbatch scripts/sol/demo.sbatch   # other runs
# The server prints "demo server ready on port <PORT>" once the four models are loaded (~2-3 min).
#SBATCH --job-name=prosody-demo
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --account=class_cse57669240fall2026
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=0-02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export HF_HUB_OFFLINE=1
source scripts/sol/env.sh
PORT=${PORT:-8765}
E6=${E6:-runs/e6-textonly-3b-seed0-3431656/sft/best}
E7=${E7:-runs/e7-standard-3b-seed0-3431477/sft/best}
E8=${E8:-runs/e8-matched-3b-seed0-3431475/sft/best}
echo "node: $(hostname)  port: $PORT"
python -m demo.server --port "$PORT" --e6 "$E6" --e7 "$E7" --e8 "$E8"
