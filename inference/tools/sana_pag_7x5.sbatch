#!/usr/bin/env bash
#SBATCH --job-name=sana-pag-7x5
#SBATCH --partition=rocky
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=6
#SBATCH --time=1:00:00
#SBATCH --output=sana-pag-7x5-%j.out

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the inference checkout}"
if type module >/dev/null 2>&1; then
  module swap gnu8 gnu14/14.1 2>/dev/null || module load gnu14/14.1
fi

: "${SANA_PATH:?Set SANA_PATH to the SANA checkpoint}"
: "${SANA_PAG_MANIFEST:?Set SANA_PAG_MANIFEST to selected prompts.json}"
: "${SANA_PAG_SOURCE:?Set SANA_PAG_SOURCE to the original 100 prompts.json}"
: "${SANA_PAG_OUTPUT:?Set SANA_PAG_OUTPUT to the output root}"
case_id=${1:?Pass PAG case A-G}
python=${CFGBENCH_PYTHON:-$HOME/_.venv/.venv/bin/python}
export VIRTUAL_ENV=$(dirname "$(dirname "$python")")
export PATH="$VIRTUAL_ENV/bin:$PATH"
export TMPDIR=${SLURM_TMPDIR:-/tmp/assergievskii/sana-pag-$SLURM_JOB_ID}
mkdir -p "$TMPDIR"

PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" "$python" tools/sana_pag_7x5.py run \
  --case "$case_id" --manifest "$SANA_PAG_MANIFEST" \
  --source "$SANA_PAG_SOURCE" --model-path "$SANA_PATH" \
  --output-root "$SANA_PAG_OUTPUT"
