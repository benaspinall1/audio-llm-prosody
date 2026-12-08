#!/bin/bash
# CPU gate before any GPU job: data root, all 8,122 rows load, padded clips (90 missing = q6ec2),
# 20 kHz -> 16 kHz resample of every clip, no id/path leakage, pinned snapshot of $MODEL cached.
#   MODEL=3b|7b; writes runs/preflight-$MODEL-<job>/PREFLIGHT.json
#SBATCH --job-name=kit-preflight
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0-00:45:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
source "$SLURM_SUBMIT_DIR/sol/common.sh"
find_python
find_data_root
describe_env
OUT="$KIT_ROOT/runs/preflight-$MODEL-$SLURM_JOB_ID"
mkdir -p "$OUT"
cd "$SRC"
"$PY" -m padded_kit.preflight --data-root "$DATA_ROOT" --out "$OUT/PREFLIGHT.json" \
    --smoke-ids "$OUT/smoke_ids_eval.txt" --models 3b,7b --require-models "$MODEL"
cmp "$OUT/smoke_ids_eval.txt" "$KIT_ROOT/smoke_ids_eval.txt" && echo "smoke ids match the kit's list"
