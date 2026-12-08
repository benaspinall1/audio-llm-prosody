#!/bin/bash
# Submit the seven-tag scored runs from a Sol login node, from anywhere (it cd's to the kit root).
#
#   bash sol/submit.sh check                 # login node, no job: show env / data root / model cache it would use
#   bash sol/submit.sh fetch [3b|7b|both]    # CPU job: download pinned snapshots into $HF_HOME (default both)
#   bash sol/submit.sh 3b smoke              # preflight (CPU) -> GPU smoke gate, 15 eval rows
#   bash sol/submit.sh 3b full               # preflight -> smoke -> train/eval/test array -> calibrate
#   bash sol/submit.sh 7b smoke | 7b full    # same for 7B
#   bash sol/submit.sh 3b calibrate RUN_NAME # re-run calibration on runs/RUN_NAME
# Options (before the model): --after JOBID (wait for that job), --original (AUDIO_MODE=original;
# default is padded). Each later job runs only if the previous one exits 0 (afterok), so the full
# array never starts unless the smoke gate passed. Environment overrides: ACCT, GPU (default a100:1),
# ENV_DIR, DATA_ROOT, HF_HOME.
set -euo pipefail
cd "$(dirname "$0")/.."
source sol/common.sh
mkdir -p logs runs

DEPEND=() AUDIO_MODE=padded
while [ $# -gt 0 ]; do
    case "$1" in
        --after) DEPEND=(--dependency=afterok:"$2"); shift 2 ;;
        --original) AUDIO_MODE=original; shift ;;
        *) break ;;
    esac
done
ACCT=${ACCT:-$(sacctmgr -nP show assoc user="$USER" format=account 2>/dev/null | grep -m1 cse576 || true)}
ACCOUNT=(); [ -n "$ACCT" ] && ACCOUNT=(-A "$ACCT")
GPU=${GPU:-a100:1}

case "${1:-}" in
    check)
        find_python && find_data_root && describe_env
        cd "$SRC" && "$PY" -c "
from padded_kit.preflight import check_models; import json
print(json.dumps(check_models(['3b', '7b']), indent=1))"
        exit 0 ;;
    fetch)
        case "${2:-both}" in both|3b|7b) ;; *) echo "fetch 3b|7b|both" >&2; exit 2 ;; esac
        sbatch "${ACCOUNT[@]}" "${DEPEND[@]}" --export=ALL,WHICH="${2:-both}" sol/fetch_models.sbatch
        exit 0 ;;
    3b|7b) MODEL=$1 ;;
    *) sed -n '2,16p' "$0"; exit 2 ;;
esac
STAGE=${2:-}
if [ "$MODEL" = 7b ]; then FULL_TIME=0-08:00:00; else FULL_TIME=0-04:00:00; fi
STAMP=$(date +%Y%m%d-%H%M%S)
NAME="qwen${MODEL}-scored7-${AUDIO_MODE}"

if [ "$STAGE" = calibrate ]; then
    sbatch "${ACCOUNT[@]}" "${DEPEND[@]}" --export=ALL,RUN_NAME="$3" sol/calibrate.sbatch
    exit 0
fi
[ "$STAGE" = smoke ] || [ "$STAGE" = full ] || { echo "stage must be smoke, full or calibrate" >&2; exit 2; }

PRE=$(sbatch --parsable "${ACCOUNT[@]}" "${DEPEND[@]}" --export=ALL,MODEL="$MODEL" sol/preflight.sbatch)
echo "preflight $PRE   logs/kit-preflight-$PRE.out"
SMOKE_NAME="$NAME-smoke-$STAMP"
SMOKE=$(sbatch --parsable "${ACCOUNT[@]}" --dependency=afterok:"$PRE" --job-name="kit-$MODEL-smoke" \
    --gres=gpu:"$GPU" --time=0-01:00:00 --array=0 \
    --export=ALL,MODEL="$MODEL",STAGE=smoke,RUN_NAME="$SMOKE_NAME",AUDIO_MODE="$AUDIO_MODE" sol/scored.sbatch)
echo "smoke $SMOKE   runs/$SMOKE_NAME/eval   logs/kit-$MODEL-smoke-${SMOKE}_0.out"
if [ "$STAGE" = full ]; then
    FULL_NAME="$NAME-full-$STAMP"
    FULL=$(sbatch --parsable "${ACCOUNT[@]}" --dependency=afterok:"$SMOKE" --job-name="kit-$MODEL-full" \
        --gres=gpu:"$GPU" --time="$FULL_TIME" --array=0-2 \
        --export=ALL,MODEL="$MODEL",STAGE=full,RUN_NAME="$FULL_NAME",AUDIO_MODE="$AUDIO_MODE" sol/scored.sbatch)
    echo "full array $FULL (0=train 1=eval 2=test)   runs/$FULL_NAME/{train,eval,test}"
    CAL=$(sbatch --parsable "${ACCOUNT[@]}" --dependency=afterok:"$FULL" \
        --export=ALL,RUN_NAME="$FULL_NAME" sol/calibrate.sbatch)
    echo "calibrate $CAL   runs/$FULL_NAME/calibration/report.md"
fi
echo "watch: bash sol/status.sh"
