#!/usr/bin/env bash
#SBATCH --partition=rocky
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --time=02:00:00
set -euo pipefail
cd "${DPG_EDGE_CODE:?Set isolated code checkout}"
if type module >/dev/null 2>&1; then
  module swap gnu8 gnu14/14.1 2>/dev/null || module load gnu14/14.1
fi
python=${CFGBENCH_PYTHON:-$HOME/_.venv/.venv/bin/python}
export PATH="$(dirname "$python"):$PATH"
export VIRTUAL_ENV="$(dirname "$(dirname "$python")")"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export DPG_ROOT=${DPG_ROOT:-$HOME/ELLA}
export DPG_PORT=$((20000 + SLURM_JOB_ID % 40000))
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
export TMPDIR=${SLURM_TMPDIR:-/tmp/assergievskii/dpg-edge-$SLURM_JOB_ID}
mkdir -p "$TMPDIR"
PYTHONPATH="$PWD" "$python" -B -u tools/dpg_boundary_followup.py run \
  --output-root "$DPG_EDGE_OUTPUT" --model "${1:?model}" --method "${2:?method}"
