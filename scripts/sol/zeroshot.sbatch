#!/bin/bash
# Zero-shot Qwen2.5-Omni-3B on the test split's original, pitch-flattened and pitch-transplanted
# padded clips (audio conditions), label-scored and uncalibrated, with the same config as the
# fine-tuning runs. Gives the zero-shot flip rate and flattening drop that the fine-tuned runs are
# compared with (results/zero_shot_padded_top10 has the original audio only). Needs prepare first.
#   sbatch scripts/sol/zeroshot.sbatch
# Output: runs/zeroshot-3b-<job>/{test,test_pitch_flat_v1,test_transplant_v1}, laid out like a
# fine-tuning run so finetune.results reads it the same way.
#SBATCH --job-name=prosody-zeroshot
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --account=class_cse57669240fall2026
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export HF_HUB_OFFLINE=1
CONFIG=${CONFIG:-baselines/configs/hcrc_native_seven_v1.json}
RUN=runs/zeroshot-3b-$SLURM_JOB_ID
source scripts/sol/env.sh
mkdir -p "$RUN"
echo "run: $RUN"

set +e
python -m baselines --backend qwen --split test --config "$CONFIG" --score-labels \
    --conditions audio_only,audio_context --output "$RUN/test"
for VARIANT in pitch_flat_v1 transplant_v1; do
    python -m baselines --backend qwen --split test --config "$CONFIG" --score-labels \
        --conditions audio_only,audio_context --audio-variant "$VARIANT" --output "$RUN/test_$VARIANT"
done
set -e
python -m finetune.score --predictions "$RUN/test/predictions.jsonl" --split test --json "$RUN/test/scores.json"
python -m finetune.score --predictions "$RUN/test_transplant_v1/predictions.jsonl" --split test \
    --truth twin --compare "$RUN/test/predictions.jsonl" --json "$RUN/test_transplant_v1/scores.json"
echo "done: $RUN"
