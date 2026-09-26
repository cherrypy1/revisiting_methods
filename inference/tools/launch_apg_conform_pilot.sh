#!/usr/bin/env bash
set -euo pipefail

cd ~/inference
module load gnu14/14.1

python=~/_.venv/.venv/bin/python
output=outputs/apg_conform_pilot
methods=(
  apg
  apg_adaptive_pcgrad
  apg_adaptive_need
  apg_adaptive_curriculum
  apg_joint_c025
  apg_joint_c050
  apg_joint_c100
)

launch() {
  local method=$1
  local attend=$2
  local bench=$3
  local ids=$4

  "$python" -m cfgbench run \
    --model flux2_klein_base \
    --method "$method" \
    --attend "$attend" \
    --benchmark "$bench" \
    --prompt-ids "$ids" \
    --stage generate \
    --seed 0 \
    --samples 1 \
    --shard-size 5 \
    --walltime 2:00:00 \
    --gpu-type v100 \
    --output-root "$output"
}

for method in "${methods[@]}"; do
  attend=latent
  if [[ "$method" == apg ]]; then
    attend=off
  fi

  launch "$method" "$attend" geneval 00082,00084,00353,00453,00457
  launch "$method" "$attend" oneig object/187,object/179,text/053,text/041,reasoning/005
  launch "$method" "$attend" dpg partiprompts82,partiprompts72,partiprompts25,109,partiprompts56
done
