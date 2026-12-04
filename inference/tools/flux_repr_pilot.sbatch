#!/usr/bin/env bash
#SBATCH --partition=rocky
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
set -euo pipefail
cd "${FLUX_REPR_CODE:?Set isolated code checkout}"
if type module >/dev/null 2>&1; then
  module swap gnu8 gnu14/14.1 2>/dev/null || module load gnu14/14.1
fi
python=${CFGBENCH_PYTHON:-$HOME/_.venv/.venv/bin/python}
export PATH="$(dirname "$python"):$PATH"
export VIRTUAL_ENV="$(dirname "$(dirname "$python")")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export DPG_ROOT=${DPG_ROOT:-$HOME/ELLA}
export DPG_PORT=$((20000 + SLURM_JOB_ID % 40000))
export TMPDIR=${SLURM_TMPDIR:-/tmp/assergievskii/flux-repr-$SLURM_JOB_ID}
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
mkdir -p "$TMPDIR"
task=${1:?Pass smoke, report or a method}
if [[ "$task" == smoke || "$task" == report ]]; then
  PYTHONPATH="$PWD" "$python" -B -u tools/flux_repr_pilot.py "$task" --output-root "$FLUX_REPR_OUTPUT"
else
  PYTHONPATH="$PWD" "$python" -B -u tools/flux_repr_pilot.py run --method "$task" --output-root "$FLUX_REPR_OUTPUT"
fi
