#!/bin/bash
# Sourced by the Sol jobs: activates the mamba env in scratch, creating it (Python only) if missing.
# Packages are installed by prepare.sbatch; the data download needs only the standard library.
ENV_DIR=${ENV_DIR:-/scratch/$USER/envs/prosody}
export HF_HOME=${HF_HOME:-/scratch/$USER/hf}
set +u   # module and activate scripts read unset variables
module load mamba/latest
if [ ! -d "$ENV_DIR" ]; then
    mamba create -y -p "$ENV_DIR" python=3.12
fi
source activate "$ENV_DIR"
set -u
