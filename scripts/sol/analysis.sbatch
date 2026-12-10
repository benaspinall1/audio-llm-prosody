#!/bin/bash
# RQ2/RQ3 analysis inputs on one GPU, after scripts/sol/prepare.sbatch (needs the padded clips,
# speaker stats and pitch_flat_v1/transplant_v1 variants). Every step is resumable and a failed
# step does not stop the next one. Outputs go to runs/analysis-<job>/ (or $OUT):
#   features.jsonl          per-clip pitch/energy/duration summaries (CPU, a few minutes)
#   states_{3b,7b}/         Omni hidden states for linear probes (audio_only; test also flattened)
#   zs{3b,7b}_<split>[_variant]/ zero-shot Omni label scores on the seven-tag config
#   sbatch --dependency=afterok:<prepare job> scripts/sol/analysis.sbatch
#   LIMIT=20 sbatch --time=0-00:30:00 scripts/sol/analysis.sbatch   # smoke test
#   OUT=runs/analysis-<job> MODELS=7b sbatch scripts/sol/analysis.sbatch   # add 7B later
#SBATCH --job-name=analysis
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --account=class_cse57669240fall2026
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-03:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export HF_HUB_OFFLINE=1
source scripts/sol/env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv

CONFIG=baselines/configs/hcrc_native_seven_v1.json
OUT=${OUT:-runs/analysis-$SLURM_JOB_ID}
LIMIT_ARGS=()
if [ -n "${LIMIT:-}" ]; then LIMIT_ARGS=(--limit "$LIMIT"); fi
mkdir -p "$OUT"
echo "out: $OUT"

echo "== pitch features $(date +%T)"
[ -s "$OUT/features.jsonl" ] || python scripts/analysis/extract_features.py --out "$OUT/features.jsonl" "${LIMIT_ARGS[@]}"

# Zero-shot label scores: original test audio, the two pitch variants, and eval (its mean tag
# probabilities give the label-free meannorm calibration).
score() {  # tag model revision name split [variant]
    local tag=$1 model=$2 revision=$3 name=$4 split=$5 variant=${6:-}
    [ -f "$OUT/$name/metadata.json" ] && { echo "$name exists, kept"; return; }
    rm -rf "$OUT/$name"
    echo "== zero-shot $name $(date +%T)"
    python -m baselines --backend qwen --score-labels --model-id "$model" --revision "$revision" \
        --config "$CONFIG" --split "$split" --conditions audio_only,audio_context \
        ${variant:+--audio-variant "$variant"} --output "$OUT/$name" "${LIMIT_ARGS[@]}"
}
model_pass() {  # tag model revision
    local tag=$1 model=$2 revision=$3
    score "$tag" "$model" "$revision" "zs${tag}_test" test
    score "$tag" "$model" "$revision" "zs${tag}_test_pitch_flat_v1" test pitch_flat_v1
    score "$tag" "$model" "$revision" "zs${tag}_test_transplant_v1" test transplant_v1
    score "$tag" "$model" "$revision" "zs${tag}_eval" eval
    echo "== hidden states $tag $(date +%T)"
    python scripts/analysis/extract_states.py --model-id "$model" --revision "$revision" \
        --out "$OUT/states_$tag" "${LIMIT_ARGS[@]}"
}
# MODELS picks the passes; 3B by default (its zero-shot pitch tests are the control for the 3B
# fine-tuning runs). MODELS="7b" later adds 7B into the same OUT folder (finished steps are kept).
for tag in ${MODELS:-3b}; do
    case "$tag" in
        3b) model_pass 3b Qwen/Qwen2.5-Omni-3B f75b40e3da2003cdd6e1829b1f420ca70797c34e ;;
        7b) model_pass 7b Qwen/Qwen2.5-Omni-7B ae9e1690543ffd5c0221dc27f79834d0294cba00 ;;
        *) echo "unknown model $tag" >&2 ;;
    esac
done
echo "done $(date +%T): $OUT"
