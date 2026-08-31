# Running cfgbench campaigns

This repo uses the `cfgbench` runner as the primary entrypoint. Run commands from
the `inference/` repo root on the cluster.

## Environment

```bash
module load gnu14/14.1
source ~/_.venv/.venv/bin/activate
cd ~/inference
```

The Slurm worker preamble derives the active venv and repo path at runtime, so the
repo does not have to live at a hardcoded `~/geneval` path.

## Flux smoke

Use this before launching larger FLUX.2-klein runs:

```bash
nohup python -m cfgbench.cli run configs/campaigns/flux_smoke.yaml \
  > outputs/flux_smoke.run.log 2>&1 &
```

Monitor:

```bash
python -m cfgbench.cli status configs/campaigns/flux_smoke.yaml
python -m cfgbench.cli events configs/campaigns/flux_smoke.yaml -n 30
python -m cfgbench.cli health configs/campaigns/flux_smoke.yaml
```

## Main campaign

```bash
nohup python -m cfgbench.cli run configs/campaigns/main.yaml \
  > outputs/main.run.log 2>&1 &
```

## FLUX full generation campaigns

Run GenEval generation campaigns:

```bash
cd ~/inference
module load gnu14/14.1
source ~/_.venv/.venv/bin/activate
mkdir -p outputs

for c in no_cfg_geneval cfg_geneval pag_geneval seg_geneval cfgpp_geneval oseg_geneval tcfg_geneval cfg0s_geneval apg_geneval sag_geneval; do
  nohup ~/_.venv/.venv/bin/python -m cfgbench.cli run configs/campaigns/${c}.yaml --stage generate \
    > outputs/${c}.run.log 2>&1 &
done
```

Run OneIG generation campaigns:

```bash
cd ~/inference
module load gnu14/14.1
source ~/_.venv/.venv/bin/activate
mkdir -p outputs

# Keep OneIG's HuggingFace downloads out of the home quota.
export ONEIG_HF_HOME=${ONEIG_HF_HOME:-/tmp/$USER/hf_oneig}
export CFG_HF_HOME=$ONEIG_HF_HOME
export HF_HOME=$ONEIG_HF_HOME
export HF_HUB_DISABLE_XET=1

for c in no_cfg_oneig cfg_oneig pag_oneig seg_oneig cfgpp_oneig oseg_oneig tcfg_oneig cfg0s_oneig apg_oneig sag_oneig; do
  nohup ~/_.venv/.venv/bin/python -m cfgbench.cli run configs/campaigns/${c}.yaml --stage generate \
    > outputs/${c}.run.log 2>&1 &
done
```

Run DPG generation campaigns:

```bash
cd ~/inference
module load gnu14/14.1
source ~/_.venv/.venv/bin/activate
mkdir -p outputs

i=0
for c in no_cfg_dpg cfg_dpg pag_dpg seg_dpg cfgpp_dpg oseg_dpg tcfg_dpg cfg0s_dpg apg_dpg sag_dpg; do
  port=$((29500 + i))
  nohup env DPG_PORT="$port" \
    ~/_.venv/.venv/bin/python -m cfgbench.cli run configs/campaigns/${c}.yaml --stage generate \
    > outputs/${c}.run.log 2>&1 &
  i=$((i + 1))
done
```

## Validation

Validation uses the complete generated image sets. Per-image metrics already
present in `sample_0.json` are preserved and skipped. Each validation job uses
one V100 GPU.

Run GenEval through its separate mmdet 2.x environment:

```bash
cd ~/inference
export GENEVAL_MM_CONFIG=~/geneval-bench/mmdetection-v2/configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py

for c in no_cfg_geneval cfg_geneval pag_geneval seg_geneval cfgpp_geneval oseg_geneval tcfg_geneval cfg0s_geneval apg_geneval sag_geneval; do
  nohup ~/.venv_geneval_eval/bin/python -m cfgbench.cli run configs/campaigns/${c}.yaml --stage validate \
    > outputs/${c}.validate.log 2>&1 &
done
```

Run DPG through the main environment:

```bash
cd ~/inference
source ~/.config/cfgbench/dpg.env

i=0
for c in no_cfg_dpg cfg_dpg pag_dpg seg_dpg cfgpp_dpg oseg_dpg tcfg_dpg cfg0s_dpg apg_dpg sag_dpg; do
  port=$((29500 + i))
  nohup env DPG_PORT="$port" \
    ~/_.venv/.venv/bin/python -m cfgbench.cli run configs/campaigns/${c}.yaml --stage validate \
    > outputs/${c}.validate.log 2>&1 &
  i=$((i + 1))
done
```

Run OneIG object-only directly when needed:

```bash
cd ~/inference
HF_HOME=~/.cache/huggingface ONEIG_OBJECT_PROMPTS=all ONEIG_OBJECT_GPUS=1 \
  bash scripts/run_oneig_object20_eval.sh
```

Run OneIG text-only over all already generated text prompts. This scorer uses
`Qwen/Qwen2.5-VL-7B-Instruct`, so keep the Qwen HuggingFace cache until text
validation is finished. If the home quota is tight, point `HF_HOME` to scratch
or node-local temporary storage before submitting:

```bash
cd ~/inference
HF_HOME=~/.cache/huggingface ONEIG_TEXT_PROMPTS=all ONEIG_TEXT_GPUS=1 ONEIG_TEXT_WALLTIME=01:20:00 \
  bash scripts/run_oneig_text_eval.sh
```

Run OneIG reasoning-only over all already generated reasoning prompts. Reasoning
does not use Qwen; it uses LLM2CLIP checkpoints:
`openai/clip-vit-large-patch14-336`, `microsoft/LLM2CLIP-Openai-L-14-336`,
and `microsoft/LLM2CLIP-Llama-3-8B-Instruct-CC-Finetuned`.
On V100, the helper applies `scripts/patch_oneig_reasoning_v100.py` inside each
Slurm job to replace LLM2Vec's FlashAttention2-only guard with an eager fallback.
It scans generated sidecars instead of the possibly stale campaign manifest and
submits only campaigns with unfinished reasoning metrics. Existing per-image
metrics are preserved. Each job requests one V100 GPU by default.

```bash
cd ~/inference
HF_HOME=~/.cache/huggingface ONEIG_REASONING_PROMPTS=all ONEIG_REASONING_GPUS=1 ONEIG_REASONING_WALLTIME=01:20:00 \
  bash scripts/run_oneig_reasoning_eval.sh
```

Monitor:

```bash
for c in no_cfg_dpg cfg_dpg pag_dpg seg_dpg cfgpp_dpg oseg_dpg tcfg_dpg cfg0s_dpg apg_dpg sag_dpg \
         no_cfg_geneval cfg_geneval pag_geneval seg_geneval cfgpp_geneval oseg_geneval tcfg_geneval cfg0s_geneval apg_geneval sag_geneval \
         no_cfg_oneig cfg_oneig pag_oneig seg_oneig cfgpp_oneig oseg_oneig tcfg_oneig cfg0s_oneig apg_oneig sag_oneig; do
  ~/_.venv/.venv/bin/python -m cfgbench.cli status configs/campaigns/${c}.yaml
done
```

Build report after completion:

```bash
python -m cfgbench.cli report configs/campaigns/main.yaml
```

## Bootstrap confidence intervals

For the FLUX columns of the main table, prompts are the independent sampling
units. Download the evaluated FLUX JSON sidecars from the cluster to the local
repository; generated images and SD3.5 outputs are excluded:

```bash
# Run locally from the repository root. Replace the SSH target with the
# login-node address used for the cluster.
inference/scripts/sync_per_prompt_scores.sh USER@LOGIN_HOST inference
```

The default remote paths are `~/inference` and `~/OneIG-Benchmark`. Override
the latter when needed:

```bash
CFGBENCH_ONEIG_ROOT=path/to/OneIG-Benchmark \
  inference/scripts/sync_per_prompt_scores.sh USER@LOGIN_HOST path/to/inference
```

The files are stored under `results/per_prompt`. Compute 10,000 deterministic
prompt-level percentile bootstrap replicates and 95% confidence intervals:

```bash
python inference/scripts/bootstrap_main_table.py
```

Outputs are written to `results/bootstrap`:

- `main_table_ci.csv`: full-precision estimates, intervals, and prompt counts;
- `main_table_ci.md`: readable combined table;
- `main_table_ci_rows.tex`: LaTeX-ready table rows;
- `benchmark_gates.csv` / `.md`: one common paired 95% margin per benchmark;
- `benchmark_gate_rows.tex`: LaTeX-ready margin row for the table header;
- `bootstrap_metadata.json`: replicate count, confidence level, and seed.

Aggregation follows each benchmark. GenEval first averages multiple samples for
the same prompt, resamples prompts within each category, and macro-averages the
categories. DPG-Bench resamples prompt scores and reports mean$\times$100.
OneIG object and reasoning resample prompt scores directly. OneIG text resamples
prompt-level ED/CR/WAC tuples and recomputes the official nonlinear score,
including word-count-weighted WAC, for every replicate. Warnings about differing
prompt sets must be resolved or reported before using the intervals in the
paper.

The common benchmark margin uses synchronized prompt resamples for every guided
method and CFG. Let $\Delta_m=S_m-S_{\mathrm{CFG}}$. For bootstrap replicate
$r$, its centered error is
$e_m^{(r)}=(S_m^{(r)}-S_{\mathrm{CFG}}^{(r)})-\Delta_m$. The reported margin is
$\epsilon_b=Q_{0.95}(|e_m^{(r)}|)$, pooled over guided alternatives. A difference
from CFG within this common benchmark-level margin is treated as unresolved.

## Prompt inspection

```bash
python -m cfgbench.cli prompts geneval -n 5
python -m cfgbench.cli prompts oneig -n 5
python -m cfgbench.cli prompts dpg -n 5
```

## External assets

Defaults:

- `GENEVAL_ROOT=$HOME/geneval-bench`
- `ONEIG_ROOT=$HOME/OneIG-Benchmark`
- `DPG_ROOT=$HOME/ELLA`
- `FLUX2_MODEL_ID=black-forest-labs/FLUX.2-klein-base-4B`

Override any of them via env vars if your cluster layout differs.
