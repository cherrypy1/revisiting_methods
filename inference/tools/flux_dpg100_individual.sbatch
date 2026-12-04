#!/usr/bin/env bash
#SBATCH --job-name=flux-ind-dpg100
#SBATCH --partition=rocky
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --time=12:00:00
#SBATCH --output=flux-ind-dpg100-%j.out

set -euo pipefail

cd "${FLUX_DPG_CODE:?Set FLUX_DPG_CODE to the isolated inference checkout}"
if type module >/dev/null 2>&1; then
  module swap gnu8 gnu14/14.1 2>/dev/null || module load gnu14/14.1
fi

: "${FLUX_DPG_MANIFEST:?Set FLUX_DPG_MANIFEST to the frozen prompts.json}"
: "${FLUX_DPG_PLAN:?Set FLUX_DPG_PLAN to the frozen plan.json}"
: "${FLUX_DPG_OUTPUT:?Set FLUX_DPG_OUTPUT to the output root}"
method=${1:?Pass a guidance method}
variant=${2:?Pass current, minus25 or plus25}
python=${CFGBENCH_PYTHON:-$HOME/_.venv/.venv/bin/python}
export VIRTUAL_ENV=$(dirname "$(dirname "$python")")
export PATH="$VIRTUAL_ENV/bin:$PATH"
export DPG_ROOT=${DPG_ROOT:-$HOME/ELLA}
export DPG_PROMPTS=${DPG_PROMPTS:-$DPG_ROOT/dpg_bench/prompts}
export DPG_PORT=$((20000 + SLURM_JOB_ID % 40000))
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TMPDIR=${SLURM_TMPDIR:-/tmp/assergievskii/flux-ind-dpg100-$SLURM_JOB_ID}
mkdir -p "$TMPDIR"

PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" "$python" tools/flux_dpg100_individual.py run \
  --method "$method" --variant "$variant" --manifest "$FLUX_DPG_MANIFEST" \
  --plan "$FLUX_DPG_PLAN" --output-root "$FLUX_DPG_OUTPUT"
