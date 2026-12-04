#!/bin/bash -l
#SBATCH --partition=rocky
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --time=00:40:00
set -euo pipefail
module swap gnu8 gnu14/14.1 2>/dev/null || module load gnu14/14.1
cd /home/assergievskii/inference_flux_repr
export VIRTUAL_ENV=/home/assergievskii/_.venv/.venv
export PATH="$VIRTUAL_ENV/bin:$PATH" PYTHONPATH="$PWD/tools:$PWD"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export DPG_ROOT="$HOME/ELLA" DPG_PORT=$((20000 + SLURM_JOB_ID % 40000))
export TMPDIR=${SLURM_TMPDIR:-/tmp/assergievskii/flux-control-$SLURM_JOB_ID}
mkdir -p "$TMPDIR"
scale=${2:-4.5}
"$VIRTUAL_ENV/bin/python" -Bu experiments/flux_cfg_pag_five_20261203/control.py "$1" --scale "$scale"
if [[ "$scale" == "4.5" ]]; then
    exec "$VIRTUAL_ENV/bin/python" -Bu experiments/flux_cfg_pag_five_20261203/matched_terms.py "$1"
fi
