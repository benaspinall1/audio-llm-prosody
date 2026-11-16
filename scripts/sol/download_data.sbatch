#!/bin/bash
# Download the data into scratch, once, as a CPU batch job (separate from fine-tuning):
# all HCRC Map Task recordings, the clips for the top 10 short phrases, and the split files.
# Clone the repository into /scratch/$USER first, so everything lands in scratch. From its root:
#   mkdir -p logs && sbatch scripts/sol/download_data.sbatch
# Files already on disk are skipped, so if it hits the time limit, submit it again.
#SBATCH --job-name=prosody-data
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
df -h "$PWD" | tail -n 1

echo "== HCRC Map Task recordings -> hcrcmaptask.nxtformatv2-1/maptaskv2-1/Data/signals"
# Kept on disk: the clip export below would otherwise fetch and delete each recording once per word.
# Skipped when all 128 are already there (e.g. copied from a teammate), so the job needs no internet.
SIGNALS=hcrcmaptask.nxtformatv2-1/maptaskv2-1/Data/signals
HAVE=$(find "$SIGNALS" -maxdepth 1 -name '*.wav' 2>/dev/null | wc -l)
if [ "$HAVE" -ge 128 ]; then
    echo "all $HAVE recordings present, skipping download"
else
    python -m hcrc.download_maptask --all
fi

echo "== clips for the top 10 short phrases -> exports/"
python -c "from data_loader import DataLoader; print(DataLoader().download_all(top_n=10), 'new clips')"

echo "== split files -> exports/splits/"
python -c "from data_writer import DataWriter; print({k: v['count'] for k, v in DataWriter().write_instance_splits().items()})"
du -sh hcrcmaptask.nxtformatv2-1/maptaskv2-1/Data/signals exports
echo "Data download done."
