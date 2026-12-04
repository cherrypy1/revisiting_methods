#!/bin/bash -l
#SBATCH --partition=rocky
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --time=00:30:00
set -euo pipefail
module swap gnu8 gnu14/14.1 2>/dev/null || module load gnu14/14.1
cd /home/assergievskii/inference_flux_repr
export VIRTUAL_ENV=/home/assergievskii/_.venv/.venv
export PATH="$VIRTUAL_ENV/bin:$PATH" PYTHONPATH="$PWD/tools:$PWD"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$VIRTUAL_ENV/bin/python" -Bu experiments/flux_cfg_pag_five_20261203/pag_ablation.py "$1" "$2"
