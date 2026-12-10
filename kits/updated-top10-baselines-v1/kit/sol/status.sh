#!/bin/bash
# Queue, newest kit logs, and every run's gate.   bash sol/status.sh
cd "$(dirname "$0")/.."
squeue --me --format="%.14i %.18j %.9T %.11M %.11l %.24R"
echo
for log in $(ls -t logs/kit-*.out 2>/dev/null | head -4); do
    echo "== $log"; tail -n 6 "$log"
done
echo
for g in $(ls -t runs/*/*/GATE.json 2>/dev/null); do
    echo "$g: $(python3 -c "import json,sys; g=json.load(open(sys.argv[1])); print('PASS' if g['passed'] else 'FAIL', g['reason_counts'])" "$g")"
done
ls -d runs/*/SMOKE_PASSED runs/*/calibration/report.md 2>/dev/null
