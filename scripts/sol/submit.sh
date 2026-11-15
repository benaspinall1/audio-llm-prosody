#!/bin/bash
# Submit setup and training from a Sol login node; training starts only if setup succeeds.
# Run from the repository root:
#   bash scripts/sol/submit.sh            # setup (if needed) -> 3-seed training
#   bash scripts/sol/submit.sh --smoke    # setup (if needed) -> one short training run
#   bash scripts/sol/submit.sh --no-setup # training only (setup already finished)
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs runs   # Slurm writes logs/ before the job starts

SETUP=1 TRAIN_ARGS=()
for arg in "$@"; do
    case "$arg" in
        --smoke) TRAIN_ARGS+=(--array=0 --export=ALL,SMOKE=1) ;;
        --no-setup) SETUP= ;;
        *) echo "unknown option $arg" >&2; exit 2 ;;
    esac
done

DEPEND=()
if [ -n "$SETUP" ]; then
    SETUP_ID=$(sbatch --parsable scripts/sol/setup.sbatch)
    echo "setup job $SETUP_ID  (log: logs/prosody-setup-$SETUP_ID.out)"
    DEPEND=(--dependency=afterok:"$SETUP_ID")
fi
TRAIN_ID=$(sbatch --parsable "${DEPEND[@]}" "${TRAIN_ARGS[@]}" scripts/sol/train.sbatch)
echo "train job $TRAIN_ID  (logs: logs/prosody-train-${TRAIN_ID}_<seed>.out)"
echo "check on it with: bash scripts/sol/status.sh"
