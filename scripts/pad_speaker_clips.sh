#!/bin/bash
# Cut a padded speaker-channel clip for every instance under exports/.
# An existing padded wav is left in place, so this script can be run again.
#
# On this machine, from the repository root:
#   bash scripts/pad_speaker_clips.sh
#
# On ASU Sol, submit scripts/sol/pad_speaker_clips.sbatch instead.
# Pass another export folder as the first argument when exports/ is not the one you want.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
root="${1:-exports}"
echo "== padded speaker clips -> $root"
python3 -m dialogue_data.speaker_clip padded "$root"
echo "Padded clips done."
