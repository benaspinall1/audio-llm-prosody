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
if [ ! -x "$ENV_DIR/bin/python" ]; then
    mamba create -y -p "$ENV_DIR" python=3.12 pip
fi
# If the env is already active (a shell that sourced this before, or a job that inherited the
# login shell's environment), `source activate` does nothing while `module load` has just put
# mamba's own python first on PATH. So put the env's bin first explicitly.
source activate "$ENV_DIR"
export PATH="$ENV_DIR/bin:$PATH"
hash -r
set -u
