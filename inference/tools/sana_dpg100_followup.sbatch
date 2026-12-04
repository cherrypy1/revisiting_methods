#!/usr/bin/env bash
#SBATCH --job-name=sana-dpg100-followup
#SBATCH --partition=rocky
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --time=4:00:00
#SBATCH --output=sana-dpg100-followup-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the inference checkout}"
if type module >/dev/null 2>&1; then
  module swap gnu8 gnu14/14.1 2>/dev/null || module load gnu14/14.1
fi

: "${SANA_PATH:?Set SANA_PATH to the SANA checkpoint}"
: "${SANA_DPG_MANIFEST:?Set SANA_DPG_MANIFEST to the frozen prompts.json}"
: "${SANA_DPG_OUTPUT:?Set SANA_DPG_OUTPUT to the output root}"
method=${1:?Pass a method}
variant=${2:?Pass a follow-up variant}
python=${CFGBENCH_PYTHON:-$HOME/_.venv/.venv/bin/python}
export VIRTUAL_ENV=$(dirname "$(dirname "$python")")
export PATH="$VIRTUAL_ENV/bin:$PATH"
export DPG_ROOT=${DPG_ROOT:-$HOME/ELLA}
export DPG_PROMPTS=${DPG_PROMPTS:-$DPG_ROOT/dpg_bench/prompts}
export DPG_PORT=$((20000 + SLURM_JOB_ID % 40000))
export TMPDIR=${SLURM_TMPDIR:-/tmp/assergievskii/sana-dpg100-followup-$SLURM_JOB_ID}
mkdir -p "$TMPDIR"

PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" "$python" tools/sana_dpg100_followup.py run \
  --method "$method" --variant "$variant" \
  --manifest "$SANA_DPG_MANIFEST" --model-path "$SANA_PATH" \
  --output-root "$SANA_DPG_OUTPUT"
