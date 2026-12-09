#!/bin/bash
# RQ2/RQ3 analysis inputs on one GPU, after scripts/sol/prepare.sbatch (needs the padded clips,
# speaker stats and pitch_flat_v1/transplant_v1 variants). Every step is resumable and a failed
# step does not stop the next one. Outputs go to runs/analysis-<job>/ (or $OUT):
#   features.jsonl          per-clip pitch/energy/duration summaries (CPU, a few minutes)
#   states_7b/              Omni-7B hidden states for linear probes (audio_only; test also flattened)
#   zs7b_<split>[_variant]/ zero-shot Omni-7B label scores on the seven-tag config
#   sbatch --dependency=afterok:<prepare job> scripts/sol/analysis.sbatch
#   LIMIT=20 sbatch --time=0-00:30:00 scripts/sol/analysis.sbatch   # smoke test
#SBATCH --job-name=analysis-7b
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
MODEL=Qwen/Qwen2.5-Omni-7B
REVISION=ae9e1690543ffd5c0221dc27f79834d0294cba00
OUT=${OUT:-runs/analysis-$SLURM_JOB_ID}
LIMIT_ARGS=()
if [ -n "${LIMIT:-}" ]; then LIMIT_ARGS=(--limit "$LIMIT"); fi
mkdir -p "$OUT"
echo "out: $OUT"

echo "== pitch features $(date +%T)"
[ -s "$OUT/features.jsonl" ] || python scripts/analysis/extract_features.py --out "$OUT/features.jsonl" "${LIMIT_ARGS[@]}"

echo "== hidden states $(date +%T)"
python scripts/analysis/extract_states.py --model-id "$MODEL" --revision "$REVISION" \
    --out "$OUT/states_7b" "${LIMIT_ARGS[@]}"

# Zero-shot label scores on the same model and clips: original test audio, the two pitch
# variants, and eval (its mean tag probabilities give the label-free meannorm calibration).
score() {  # name split [variant]
    local name=$1 split=$2 variant=${3:-}
    [ -f "$OUT/$name/metadata.json" ] && { echo "$name exists, kept"; return; }
    rm -rf "$OUT/$name"
    echo "== zero-shot $name $(date +%T)"
    python -m baselines --backend qwen --score-labels --model-id "$MODEL" --revision "$REVISION" \
        --config "$CONFIG" --split "$split" --conditions audio_only,audio_context \
        ${variant:+--audio-variant "$variant"} --output "$OUT/$name" "${LIMIT_ARGS[@]}"
}
score zs7b_test test
score zs7b_test_pitch_flat_v1 test pitch_flat_v1
score zs7b_test_transplant_v1 test transplant_v1
score zs7b_eval eval
echo "done $(date +%T): $OUT"
