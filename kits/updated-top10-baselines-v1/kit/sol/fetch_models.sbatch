#!/bin/bash
# Download the pinned Qwen2.5-Omni snapshots into $HF_HOME (CPU job; compute nodes have internet).
# Skips files already present. WHICH=both (default), 3b or 7b.
#   sbatch -A "$ACCT" --export=ALL,WHICH=both sol/fetch_models.sbatch     (submit.sh fetch does this)
#SBATCH --job-name=kit-fetch-models
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
source "$SLURM_SUBMIT_DIR/sol/common.sh"   # submit from the kit root (submit.sh does)
find_python
describe_env || true
case "${WHICH:-both}" in both) MODELS="3b 7b" ;; *) MODELS=$WHICH ;; esac
for m in $MODELS; do
    echo "== $m ${MODEL_ID[$m]} @ ${MODEL_REV[$m]}"
    "$PY" -c "from huggingface_hub import snapshot_download as s; print(s('${MODEL_ID[$m]}', revision='${MODEL_REV[$m]}'))"
done
cd "$SRC"
"$PY" -c "
from padded_kit.preflight import check_models
import json; print(json.dumps(check_models('$MODELS'.split()), indent=1))"
