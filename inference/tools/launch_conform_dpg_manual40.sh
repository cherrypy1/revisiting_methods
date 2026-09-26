#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

if type module >/dev/null 2>&1; then
  module swap gnu8 gnu14/14.1 2>/dev/null || module load gnu14/14.1
fi

python=${CFGBENCH_PYTHON:-$HOME/_.venv/.venv/bin/python}
manifest=${CFGBENCH_PROMPT_FILE:-experiments/conform_dpg_manual40/prompts.json}
output=${CFGBENCH_OUTPUT_ROOT:-outputs/conform_dpg_manual40}

count=$("$python" -c 'from cfgbench.runs import _custom_prompts; import sys; print(len(_custom_prompts(sys.argv[1])))' "$manifest")
if [[ "$count" != "40" ]]; then
  echo "expected 40 prompts, found $count" >&2
  exit 1
fi

for spec in \
  "apg off" \
  "apg_joint_c025 latent" \
  "apg_joint_c050 latent" \
  "apg_joint_c100 latent"; do
  read -r method attend <<<"$spec"
  "$python" -m cfgbench run \
    --model flux2_klein_base \
    --method "$method" \
    --attend "$attend" \
    --benchmark custom \
    --prompt-file "$manifest" \
    --stage generate \
    --seed 0 \
    --samples 1 \
    --shard-size 40 \
    --walltime 12:00:00 \
    --gpu-type v100 \
    --output-root "$output"
done
