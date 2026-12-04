#!/bin/bash -l
#SBATCH --partition=rocky
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --time=03:00:00
set -euo pipefail
module swap gnu8 gnu14/14.1 2>/dev/null || module load gnu14/14.1
code=/home/assergievskii/inference_flux_repr
study=flux_cfg_pag_five_20261203
cd "$code"
export PYTHONPATH="$code/tools:$code"
export VIRTUAL_ENV=/home/assergievskii/_.venv/.venv
export PATH="$VIRTUAL_ENV/bin:$PATH"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for method in cfg pag; do
 if [[ ! -s "$code/outputs/$study/$1/$method/complete.json" ]]; then
   "$VIRTUAL_ENV/bin/python" -Bu "experiments/$study/capture.py" "$1" "$method"
 fi
done
