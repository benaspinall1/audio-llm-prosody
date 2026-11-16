#!/bin/bash
# Sourced by the Sol jobs: activates the mamba env in scratch, creating it (Python only) if missing.
# Packages are installed by prepare.sbatch; the data download needs only the standard library.
ENV_DIR=${ENV_DIR:-/scratch/$USER/envs/prosody}
export HF_HOME=${HF_HOME:-/scratch/$USER/hf}
# Keep package caches out of /home (100 GiB quota): conda/mamba pkgs, pip wheels, other tool caches.
export CONDA_PKGS_DIRS=${CONDA_PKGS_DIRS:-/scratch/$USER/cache/conda-pkgs}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-/scratch/$USER/cache/pip}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-/scratch/$USER/cache}
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$HF_HOME"
# Ignore ~/.local/lib/python3.12: packages installed there by other projects (an old torch,
# bitsandbytes, a half-removed urllib3) were shadowing this env and broke `import accelerate`.
export PYTHONNOUSERSITE=1
set +u   # module and activate scripts read unset variables
module load mamba/latest
if [ ! -d "$ENV_DIR" ]; then
    mamba create -y -p "$ENV_DIR" python=3.12
fi
source activate "$ENV_DIR"
set -u
