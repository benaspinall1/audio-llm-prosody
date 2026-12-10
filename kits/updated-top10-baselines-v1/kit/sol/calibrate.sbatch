#!/bin/bash
# CPU: calibrate on train outputs, choose the rule on eval, score test with conversation-bootstrap CIs.
#   RUN_NAME=<folder under runs/ with train/ eval/ test/>
#SBATCH --job-name=kit-calibrate
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0-01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
source "$SLURM_SUBMIT_DIR/sol/common.sh"
find_python
find_data_root
cd "$SRC"
"$PY" -m padded_kit.calibrate --runs "$KIT_ROOT/runs/$RUN_NAME" --data-root "$DATA_ROOT" \
    --out "$KIT_ROOT/runs/$RUN_NAME/calibration"
