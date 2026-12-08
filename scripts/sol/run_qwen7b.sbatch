#!/bin/bash
# Qwen2.5-Omni-7B zero-shot baseline on ASU Sol, all four conditions, then evaluation.
# Submit from the repository root after scripts/sol/setup_qwen7b.sh:
#   ACCT=$(sacctmgr -nP show assoc user=$USER format=account | grep cse576)
#   LIMIT=20 sbatch -A "$ACCT" scripts/sol/run_qwen7b.sbatch     # smoke test
#   sbatch -A "$ACCT" scripts/sol/run_qwen7b.sbatch              # full run (~33k rows)
# The class QOS may cap the time limit; lower --time if sbatch rejects it.
#SBATCH --job-name=qwen7b-baseline
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail

ENV_DIR=${ENV_DIR:-/scratch/$USER/envs/qwen}
export HF_HOME=${HF_HOME:-/scratch/$USER/hf}
export HF_HUB_OFFLINE=1
export MPLBACKEND=Agg
MODEL_ID=Qwen/Qwen2.5-Omni-7B
REVISION=ae9e1690543ffd5c0221dc27f79834d0294cba00

module load mamba/latest
source activate "$ENV_DIR"
nvidia-smi

if [ -n "${LIMIT:-}" ]; then
    RUN_DIR=runs/qwen7b-smoke-${SLURM_JOB_ID}
    LIMIT_ARGS=(--limit "$LIMIT")
else
    RUN_DIR=runs/qwen7b-full-${SLURM_JOB_ID}
    LIMIT_ARGS=()
fi

# The baseline exits non-zero when any row failed (e.g. the known q6ec2 missing_audio rows),
# so the evaluation still runs and the job's status shows the baseline's result.
set +e
python -m baselines --backend qwen \
    --model-id "$MODEL_ID" --revision "$REVISION" \
    --exports exports --config baselines/configs/hcrc_native_proposed_v1.json \
    --conditions all "${LIMIT_ARGS[@]}" --output "$RUN_DIR"
BASELINE_STATUS=$?
set -e

if [ -f "$RUN_DIR/predictions.jsonl" ]; then
    python evaluation.py --predictions "$RUN_DIR/predictions.jsonl" --figures-dir "$RUN_DIR/figures" \
        | tee "$RUN_DIR/evaluation_output.txt"
fi
exit $BASELINE_STATUS
