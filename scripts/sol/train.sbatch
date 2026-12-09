#!/bin/bash
# Fine-tune Qwen2.5-Omni-3B on one GPU: SFT -> flip-consistency DPO -> test-split evaluation.
# One array task per seed (0, 1, 2). Run scripts/sol/prepare.sbatch first (submit.sh chains them).
#   sbatch scripts/sol/train.sbatch                                  # full model, 3 seeds
#   sbatch --array=0 --export=ALL,SMOKE=1 scripts/sol/train.sbatch   # few-minute smoke test
#   NAME=b3 SFT_ARGS="--no-prosody --no-twins --no-matched" SKIP_DPO=1 sbatch scripts/sol/train.sbatch
# Finish the evaluation of a run that timed out after training (no retraining; finished
# evaluations are kept, unfinished ones are moved to <dir>.partial-<time> and redone):
#   sbatch --array=0 --time=03:00:00 --export=ALL,EVAL_ONLY=runs/full-seed1-3440490 scripts/sol/train.sbatch
#   (add SKIP_DPO=1 for runs trained without DPO: b3, notwins)
# A different GPU type: sbatch --gres=gpu:h100:1 scripts/sol/train.sbatch
#SBATCH --job-name=prosody-train
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --account=class_cse57669240fall2026
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-12:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export HF_HUB_OFFLINE=1
export MPLBACKEND=Agg
# The team's updated split: seven native tags (uncodable included) and the padded speaker-channel
# target clip, as in results/zero_shot_padded_top10. Test answers are label-scored (--score-labels),
# like those zero-shot runs.
CONFIG=${CONFIG:-baselines/configs/hcrc_native_seven_v1.json}
SEED=${SLURM_ARRAY_TASK_ID:-0}
NAME=${NAME:-full}
RUN=runs/${NAME}-seed${SEED}-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}
EVAL_ONLY=${EVAL_ONLY:-}
if [ -n "$EVAL_ONLY" ]; then
    RUN=${EVAL_ONLY%/}
    [ -d "$RUN/sft/best" ] || { echo "no checkpoint in $RUN/sft/best" >&2; exit 1; }
    SEED=$(basename "$RUN" | sed -E 's/.*-seed([0-9]+)-.*/\1/')
fi

source scripts/sol/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv

SMOKE_TRAIN=() SMOKE_EVAL=()
if [ -n "${SMOKE:-}" ]; then
    [ -n "$EVAL_ONLY" ] || RUN=${RUN}-smoke
    SMOKE_TRAIN=(--limit 48 --val-limit 16 --epochs 1 --log-every 1)
    SMOKE_EVAL=(--limit 16)
fi
mkdir -p "$RUN"
echo "run: $RUN"

# Validation during training answers one clip at a time (~0.75 s each on an A100), so it is capped:
# the first VAL_LIMIT validation clips by move id (whole conversations, all tags) plus their twins.
# SMOKE_TRAIN comes after VAL_ARGS on the command line, so the smoke run's smaller cap wins.
VAL_ARGS=(--val-limit "${VAL_LIMIT:-1000}")

if [ -z "$EVAL_ONLY" ]; then
    # shellcheck disable=SC2086  # SFT_ARGS is a list of flags
    python -m finetune.train sft --output "$RUN/sft" --config "$CONFIG" --seed "$SEED" \
        "${VAL_ARGS[@]}" "${SMOKE_TRAIN[@]}" ${SFT_ARGS:-}
    python -m finetune.plots "$RUN" || echo "plotting failed (training continues)"
    if [ -z "${SKIP_DPO:-}" ]; then
        python -m finetune.train dpo --init "$RUN/sft/best" --output "$RUN/dpo" --config "$CONFIG" \
            --seed "$SEED" "${VAL_ARGS[@]}" "${SMOKE_TRAIN[@]}"
        python -m finetune.plots "$RUN" || echo "plotting failed (evaluation continues)"
    fi
fi
FINAL=$RUN/sft/best
if [ -z "${SKIP_DPO:-}" ]; then FINAL=$RUN/dpo/best; fi
[ -d "$FINAL" ] || { echo "no checkpoint at $FINAL" >&2; exit 1; }

# One test evaluation through the baselines runner. An output folder whose metadata says
# "complete" is kept (so EVAL_ONLY resumes); any other existing folder is moved aside and redone.
evaluate() {
    local out=$1; shift
    if python -c "import json,sys; sys.exit(json.load(open(sys.argv[1])).get('status') != 'complete')" \
            "$out/metadata.json" 2>/dev/null; then
        echo "kept finished evaluation $out"; return 0
    fi
    [ -e "$out" ] && mv "$out" "$out.partial-$(date +%s)"
    python -m baselines --backend finetuned --split test --config "$CONFIG" --score-labels \
        --output "$out" "$@" "${SMOKE_EVAL[@]}"
}

# Test split, through the baselines runner. The model is trained in audio_context, so the audio
# conditions are evaluated on every run; the text conditions (about 2 more hours) only on seed 0
# unless TEST_CONDITIONS says otherwise. Then the pitch-flattened and pitch-transplanted audio.
# Rows that fail (e.g. the q6ec2 clips with no recording) are kept with a status; an interrupted
# run should not stop the remaining evaluations, so errors are not fatal here.
if [ "$SEED" = 0 ]; then DEFAULT_CONDITIONS=all; else DEFAULT_CONDITIONS=audio_only,audio_context; fi
TEST_CONDITIONS=${TEST_CONDITIONS:-$DEFAULT_CONDITIONS}
set +e
evaluate "$RUN/test" --checkpoint "$FINAL" --conditions "$TEST_CONDITIONS"
for VARIANT in pitch_flat_v1 transplant_v1; do
    evaluate "$RUN/test_$VARIANT" --checkpoint "$FINAL" --conditions audio_only,audio_context \
        --audio-variant "$VARIANT"
done
# SFT vs. SFT+DPO without another training run: the SFT checkpoint on audio_context, original
# and transplanted audio.
if [ -z "${SKIP_DPO:-}" ]; then
    evaluate "$RUN/test_sft" --checkpoint "$RUN/sft/best" --conditions audio_context
    evaluate "$RUN/test_sft_transplant_v1" --checkpoint "$RUN/sft/best" --conditions audio_context \
        --audio-variant transplant_v1
fi
set -e

python -m finetune.score --predictions "$RUN/test/predictions.jsonl" --split test \
    --json "$RUN/test/scores.json"
if [ -z "${SKIP_VARIANTS:-}" ]; then
    python -m finetune.score --predictions "$RUN/test_pitch_flat_v1/predictions.jsonl" --split test \
        --json "$RUN/test_pitch_flat_v1/scores.json"
    python -m finetune.score --predictions "$RUN/test_transplant_v1/predictions.jsonl" --split test \
        --truth twin --compare "$RUN/test/predictions.jsonl" --json "$RUN/test_transplant_v1/scores.json"
fi
if [ -d "$RUN/test_sft" ]; then
    python -m finetune.score --predictions "$RUN/test_sft/predictions.jsonl" --split test \
        --json "$RUN/test_sft/scores.json" || true
    python -m finetune.score --predictions "$RUN/test_sft_transplant_v1/predictions.jsonl" --split test \
        --truth twin --compare "$RUN/test_sft/predictions.jsonl" \
        --json "$RUN/test_sft_transplant_v1/scores.json" || true
fi

# Charts for this run, plus a summary over every seed of this array job that has finished so far
# (the last seed to finish writes the complete one).
python -m finetune.plots "$RUN"
if [ -z "$EVAL_ONLY" ]; then
    SEEDS=(runs/${NAME}-seed*-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}${SMOKE:+-smoke})
    python -m finetune.plots "${SEEDS[@]}" --out "runs/${NAME}-summary-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
fi
echo "done: $RUN (charts in $RUN/plots)"
