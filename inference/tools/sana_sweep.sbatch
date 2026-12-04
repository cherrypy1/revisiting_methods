#!/usr/bin/env bash
#SBATCH --job-name=sana-sweep
#SBATCH --partition=rocky
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --time=4:00:00
#SBATCH --output=sana-sweep-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this job from the inference checkout}"
if type module >/dev/null 2>&1; then
  module swap gnu8 gnu14/14.1 2>/dev/null || module load gnu14/14.1
fi

: "${SANA_PATH:?Set SANA_PATH to the local SANA diffusers checkpoint}"
: "${SANA_SWEEP_OUTPUT:?Set SANA_SWEEP_OUTPUT to a writable output directory}"
python=${CFGBENCH_PYTHON:-$HOME/_.venv/.venv/bin/python}

PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" "$python" tools/sana_parameter_sweep.py \
  --model-path "$SANA_PATH" \
  --output-dir "$SANA_SWEEP_OUTPUT" \
  --seed 0
