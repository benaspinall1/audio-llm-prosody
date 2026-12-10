#!/bin/bash
# One GPU job of the seven-tag scored run. Set by submit.sh through --export:
#   MODEL=3b|7b  STAGE=smoke|full  RUN_NAME=<folder under runs/>  AUDIO_MODE=padded (default)|original
# smoke: eval, the 15 ids in smoke_ids_eval.txt (2 per tag where they exist + 2 q6ec2 gap rows), 4 conditions.
# full:  array task 0/1/2 = train/eval/test, all rows, 4 conditions.
# Exit 0 only when padded_kit.run's gate passes (GATE.json), so afterok dependents wait for a clean run.
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
set -euo pipefail
source "$SLURM_SUBMIT_DIR/sol/common.sh"
export HF_HUB_OFFLINE=1   # weights load with local_files_only=True; nothing is fetched here
find_python
find_data_root
describe_env
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
AUDIO_MODE=${AUDIO_MODE:-padded}
SPLITS=(train eval test)
cd "$SRC"
if [ "$STAGE" = smoke ]; then
    OUT="$KIT_ROOT/runs/$RUN_NAME/eval"
    "$PY" -m padded_kit.run --data-root "$DATA_ROOT" --split eval --model "$MODEL" --audio-mode "$AUDIO_MODE" \
        --sample-ids "$KIT_ROOT/smoke_ids_eval.txt" --output "$OUT"
    "$PY" - "$OUT" <<'EOF'
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])
gate = json.loads((out / "GATE.json").read_text()); info = json.loads((out / "RUN_INFO.json").read_text())
rt = info["runtime"] or {}
print("smoke gate", gate["passed"], gate["reason_counts"], "audio checks", gate["audio_checks"])
print("model", info["model_id"], info["revision"], "snapshot", rt.get("resolved_snapshot_revision"),
      "fe rate", rt.get("feature_extractor_sampling_rate"), "gpu", rt.get("device_name"),
      "max GiB", rt.get("cuda_max_memory_allocated_gib"), "load s", rt.get("model_load_seconds"))
assert gate["passed"] and rt.get("resolved_snapshot_revision") == info["revision"]
assert rt.get("feature_extractor_sampling_rate") == 16000 and gate["audio_checks"]["source_rates"] == {"20000": 26}
EOF
    touch "$KIT_ROOT/runs/$RUN_NAME/SMOKE_PASSED"
else
    SPLIT=${SPLITS[$SLURM_ARRAY_TASK_ID]}
    "$PY" -m padded_kit.run --data-root "$DATA_ROOT" --split "$SPLIT" --model "$MODEL" \
        --audio-mode "$AUDIO_MODE" --output "$KIT_ROOT/runs/$RUN_NAME/$SPLIT"
fi
