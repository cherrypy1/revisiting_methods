#!/usr/bin/env bash
set -euo pipefail

cd ~/inference
module load gnu14/14.1

python=~/_.venv/.venv/bin/python
output=outputs/apg_conform_geneval_30
runs="$output/runs.tsv"
phase=${1:-generate}
methods=(
  apg
  apg_adaptive_pcgrad
  apg_adaptive_need
  apg_adaptive_curriculum
  apg_joint_c025
  apg_joint_c050
  apg_joint_c100
)

ids=$("$python" - <<'PY'
import random
from collections import defaultdict

from cfgbench.benchmarks.registry import get_benchmark

categories = [
    "single_object",
    "two_object",
    "counting",
    "colors",
    "position",
    "color_attr",
]
by_category = defaultdict(list)
for prompt in get_benchmark("geneval").prompts():
    by_category[prompt.category].append(prompt.id)

selected = []
for index, category in enumerate(categories):
    prompts = sorted(by_category[category])
    if len(prompts) < 30:
        raise SystemExit(f"GenEval category {category} has only {len(prompts)} prompts")
    selected.extend(sorted(random.Random(index).sample(prompts, 30)))

print(",".join(selected))
PY
)

attend_for() {
  if [[ "$1" == apg ]]; then
    echo off
  else
    echo latent
  fi
}

generate() {
  mkdir -p "$output"
  : > "$runs"
  for method in "${methods[@]}"; do
    attend=$(attend_for "$method")
    result=$("$python" -m cfgbench run \
      --model flux2_klein_base \
      --method "$method" \
      --attend "$attend" \
      --benchmark geneval \
      --prompt-ids "$ids" \
      --stage generate \
      --seed 0 \
      --samples 1 \
      --shard-size 180 \
      --walltime 12:00:00 \
      --gpu-type v100 \
      --output-root "$output")
    printf '%s\n' "$result"
    run_dir=$(printf '%s\n' "$result" | sed -n 's/^run: //p')
    printf '%s\t%s\n' "$method" "$run_dir" >> "$runs"
  done
}

validate() {
  if [[ ! -s "$runs" ]]; then
    echo "Run generate first: bash tools/launch_apg_conform_geneval_30.sh generate" >&2
    exit 1
  fi

  "$python" - "$runs" <<'PY'
import sys

from cfgbench.runs import status

missing = False
for line in open(sys.argv[1]):
    method, run_dir = line.rstrip().split("\t", 1)
    value = status(run_dir)
    print(f"{method}: {value['generated']}/{value['total']} generated")
    missing |= value["generated"] != value["total"]
if missing:
    raise SystemExit("Generation is incomplete; validation was not submitted")
PY

  while IFS=$'\t' read -r method run_dir; do
    echo "$method"
    "$python" -m cfgbench run \
      --run "$run_dir" \
      --stage validate \
      --walltime 5:00:00 \
      --gpu-type v100
  done < "$runs"
}

show_status() {
  if [[ ! -s "$runs" ]]; then
    echo "No runs found in $runs" >&2
    exit 1
  fi
  while IFS=$'\t' read -r method run_dir; do
    echo "===== $method ====="
    "$python" -m cfgbench status "$run_dir"
  done < "$runs"
}

case "$phase" in
  generate) generate ;;
  validate) validate ;;
  status) show_status ;;
  *) echo "Usage: $0 generate|validate|status" >&2; exit 2 ;;
esac
