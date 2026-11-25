#!/bin/bash
# What is queued or running, the newest log lines, and the latest validation scores.
#   bash scripts/sol/status.sh
cd "$(dirname "$0")/../.."
squeue --me --format="%.12i %.16j %.9T %.11M %.11l %.20R"
echo
for log in $(ls -t logs/prosody-*.out 2>/dev/null | head -3); do
    echo "== $log"
    tail -n 4 "$log"
done
echo
for run_log in $(ls -t runs/*/*/log.jsonl 2>/dev/null | head -3); do
    echo "== $run_log (last eval)"
    grep '"event": "eval"' "$run_log" | tail -n 1
done
