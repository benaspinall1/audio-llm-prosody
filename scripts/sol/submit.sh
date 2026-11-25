#!/bin/bash
# Submit fine-tuning from a Sol login node: prepare (CPU) -> train (GPU), train only if prepare succeeds.
# The data must be downloaded first with scripts/sol/download_data.sbatch (a separate, one-time job).
# Run from the repository root:
#   bash scripts/sol/submit.sh                 # prepare -> 3-seed training
#   bash scripts/sol/submit.sh --smoke         # prepare -> one short training run
#   bash scripts/sol/submit.sh --no-prepare    # training only (prepare already finished)
#   bash scripts/sol/submit.sh --after 123456  # start only once job 123456 (e.g. the download) succeeds
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs runs   # Slurm writes logs/ before the job starts

PREPARE=1 TRAIN_ARGS=() DEPEND=()
while [ $# -gt 0 ]; do
    case "$1" in
        --smoke) TRAIN_ARGS+=(--array=0 --export=ALL,SMOKE=1) ;;
        --no-prepare) PREPARE= ;;
        --after) DEPEND=(--dependency=afterok:"$2"); shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
    shift
done

if [ -n "$PREPARE" ]; then
    PREPARE_ID=$(sbatch --parsable "${DEPEND[@]}" scripts/sol/prepare.sbatch)
    echo "prepare job $PREPARE_ID  (log: logs/prosody-prepare-$PREPARE_ID.out)"
    DEPEND=(--dependency=afterok:"$PREPARE_ID")
fi
TRAIN_ID=$(sbatch --parsable "${DEPEND[@]}" "${TRAIN_ARGS[@]}" scripts/sol/train.sbatch)
echo "train job $TRAIN_ID  (logs: logs/prosody-train-${TRAIN_ID}_<seed>.out)"
echo "check on it with: bash scripts/sol/status.sh"
