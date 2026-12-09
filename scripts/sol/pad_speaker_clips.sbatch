#!/bin/bash
# Pad every exported instance on Sol. The same work locally is:
#   bash scripts/pad_speaker_clips.sh
# From the repository root on Sol, after this branch is checked out:
#   mkdir -p logs && sbatch scripts/sol/pad_speaker_clips.sbatch
# An existing padded wav is left in place, so a timed-out job can be submitted again.
#SBATCH --job-name=prosody-pad
#SBATCH --partition=public
#SBATCH --qos=class
#SBATCH --account=class_cse57669240fall2026
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-type=END,FAIL
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/sol/env.sh
bash scripts/pad_speaker_clips.sh exports
