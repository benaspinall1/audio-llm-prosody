#!/bin/bash
# Open the live demo from your laptop: start (or find) the demo job on Sol, tunnel to its node,
# and open the page. Connect to the ASU VPN first; SSH asks for one Duo push for the whole session.
#   ASURITE=<asurite> bash demo/connect.sh            # submits the job if none is running
#   ASURITE=<asurite> SOL_REPO=/scratch/<asurite>/audio-llm-prosody bash demo/connect.sh
#   ASURITE=<asurite> DEMO_KIT=/scratch/vprathyu/prosody-demo-kit bash demo/connect.sh   # shared kit
# Outside the CSE 576 course, add SBATCH_ACCOUNT=<account> SBATCH_QOS=<qos> (yours on Sol).
# Ctrl-C closes the tunnel; the job keeps running until its time limit (scancel it when done).
set -euo pipefail
: "${ASURITE:?set ASURITE to your ASU user name}"
HOST=$ASURITE@sol.asu.edu
REPO=${SOL_REPO:-/scratch/$ASURITE/audio-llm-prosody}
PORT=${PORT:-8765}
SOCK=$(mktemp -u /tmp/sol-demo-XXXX)

ssh -fNM -S "$SOCK" -o ControlPersist=yes "$HOST"     # one login (Duo push), reused below
trap 'ssh -S "$SOCK" -O exit "$HOST" 2>/dev/null' EXIT
sol() { ssh -S "$SOCK" "$HOST" "$@"; }

JOB=$(sol "squeue -u $ASURITE -n prosody-demo -h -o %i | head -1")
if [ -z "$JOB" ]; then
    echo "submitting the demo job in $REPO"
    JOB=$(sol "cd $REPO && git pull -q && mkdir -p logs && PORT=$PORT DEMO_KIT=${DEMO_KIT:-} ${SBATCH_ACCOUNT:+SBATCH_ACCOUNT=$SBATCH_ACCOUNT} ${SBATCH_QOS:+SBATCH_QOS=$SBATCH_QOS} sbatch --parsable scripts/sol/demo.sbatch")
fi
echo "job $JOB; waiting for the models to load (log: $REPO/logs/prosody-demo-$JOB.out)"
until sol "grep -q 'demo server ready' $REPO/logs/prosody-demo-$JOB.out 2>/dev/null"; do
    STATE=$(sol "squeue -j $JOB -h -o %T" || true)
    [ -n "$STATE" ] || { echo "job $JOB ended; see its log"; sol "tail -20 $REPO/logs/prosody-demo-$JOB.out"; exit 1; }
    printf '\r  %s ...' "$STATE"; sleep 10
done
NODE=$(sol "squeue -j $JOB -h -o %N")
echo; echo "ready on $NODE; tunnel localhost:$PORT -> $NODE:$PORT"
ssh -S "$SOCK" -O forward -L "$PORT:$NODE:$PORT" "$HOST"
open "http://localhost:$PORT" 2>/dev/null || echo "open http://localhost:$PORT"
echo "Ctrl-C to close the tunnel. Stop the job with: ssh $HOST scancel $JOB"
while true; do sleep 3600; done
