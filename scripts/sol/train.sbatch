#!/bin/bash
# Fine-tune Qwen2.5-Omni-3B on one GPU: SFT -> flip-consistency DPO -> test-split evaluation.
# One array task per seed (0, 1, 2). Run scripts/sol/setup.sbatch first (submit.sh chains them).
#   sbatch scripts/sol/train.sbatch                                  # full model, 3 seeds
#   sbatch --array=0 --export=ALL,SMOKE=1 scripts/sol/train.sbatch   # few-minute smoke test
#   NAME=b3 SFT_ARGS="--no-prosody --no-twins --no-matched" SKIP_DPO=1 sbatch scripts/sol/train.sbatch
# A different GPU type: sbatch --gres=gpu:h100:1 scripts/sol/train.sbatch
#SBATCH --job-name=prosody-train
#SBATCH --partition=general
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-12:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

ENV_DIR=${ENV_DIR:-/scratch/$USER/envs/prosody}
export HF_HOME=${HF_HOME:-/scratch/$USER/hf}
export HF_HUB_OFFLINE=1
export MPLBACKEND=Agg
CONFIG=${CONFIG:-baselines/configs/hcrc_native_proposed_v1.json}
SEED=${SLURM_ARRAY_TASK_ID:-0}
NAME=${NAME:-full}
RUN=runs/${NAME}-seed${SEED}-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}

module load mamba/latest
source activate "$ENV_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv

SMOKE_TRAIN=() SMOKE_EVAL=()
if [ -n "${SMOKE:-}" ]; then
    RUN=${RUN}-smoke
    SMOKE_TRAIN=(--limit 48 --val-limit 16 --epochs 1 --log-every 1)
    SMOKE_EVAL=(--limit 16)
fi
mkdir -p "$RUN"
echo "run: $RUN"

# shellcheck disable=SC2086  # SFT_ARGS is a list of flags
python -m finetune.train sft --output "$RUN/sft" --config "$CONFIG" --seed "$SEED" "${SMOKE_TRAIN[@]}" ${SFT_ARGS:-}
python -m finetune.plots "$RUN" || echo "plotting failed (training continues)"
FINAL=$RUN/sft/best
if [ -z "${SKIP_DPO:-}" ]; then
    python -m finetune.train dpo --init "$RUN/sft/best" --output "$RUN/dpo" --config "$CONFIG" \
        --seed "$SEED" "${SMOKE_TRAIN[@]}"
    python -m finetune.plots "$RUN" || echo "plotting failed (evaluation continues)"
    FINAL=$RUN/dpo/best
fi

# Test split, through the baselines runner: original audio (all four conditions), then the
# pitch-flattened and pitch-transplanted audio (audio conditions). Rows that fail (e.g. the
# q6ec2 clips with no recording) are kept with a status; an interrupted run should not stop
# the remaining evaluations, so errors are not fatal here.
set +e
python -m baselines --backend finetuned --checkpoint "$FINAL" --split test --config "$CONFIG" \
    --conditions all --output "$RUN/test" "${SMOKE_EVAL[@]}"
for VARIANT in pitch_flat_v1 transplant_v1; do
    python -m baselines --backend finetuned --checkpoint "$FINAL" --split test --config "$CONFIG" \
        --conditions audio_only,audio_context --audio-variant "$VARIANT" \
        --output "$RUN/test_$VARIANT" "${SMOKE_EVAL[@]}"
done
set -e

python -m finetune.score --predictions "$RUN/test/predictions.jsonl" --split test \
    --json "$RUN/test/scores.json"
python -m finetune.score --predictions "$RUN/test_pitch_flat_v1/predictions.jsonl" --split test \
    --json "$RUN/test_pitch_flat_v1/scores.json"
python -m finetune.score --predictions "$RUN/test_transplant_v1/predictions.jsonl" --split test \
    --truth twin --compare "$RUN/test/predictions.jsonl" --json "$RUN/test_transplant_v1/scores.json"

# Charts for this run, plus a summary over every seed of this array job that has finished so far
# (the last seed to finish writes the complete one).
python -m finetune.plots "$RUN"
SEEDS=(runs/${NAME}-seed*-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}${SMOKE:+-smoke})
python -m finetune.plots "${SEEDS[@]}" --out "runs/${NAME}-summary-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
echo "done: $RUN (charts in $RUN/plots)"
