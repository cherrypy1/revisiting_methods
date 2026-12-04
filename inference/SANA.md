# SANA 1.5 experiments

The SANA pipelines use FP32 on V100 and the checkpoint's DPM-Solver++ 2M scheduler.
Set `SANA_PATH` to a local Diffusers checkpoint directory containing `model_index.json`.
The ten method configs are in `configs/sana/`. SEG and OSEG blur queries in SANA's
ReLU linear attention, so their attention perturbations are adaptations of the
methods originally defined for softmax attention.

## Selected SANA settings (updated 2026-10-14)

Latest selections used by the comparison-tile manifests are listed below.
Historical experiment baselines are fixed separately.

| Method | CFG scale | Method parameters |
| --- | ---: | --- |
| CFG | 4.5 | — |
| APG | 6 | `apg_eta=0`, `apg_step_radius=40`, `apg_momentum=-0.5` |
| CFG-Zero* | 4.5 | `zero_steps=1`, `use_zero_init=True` |
| CFG++ | 4.5 | `cfgpp_w=0.91` (effective guidance weight) |
| SEG | 4 | `ptb_scale=2`, `seg_blur_sigma=10` |
| SAG | 4 | `ptb_scale=0.4`, `sag_blur_sigma=3` |
| TCFG | 7.8 | `tcfg_rank=1` |
| OSEG | 3.5 | `ptb_scale=0.7`, `seg_blur_sigma=5` |
| PAG | 4 | `ptb_scale=0.5`, attention layer 8 |

SAG, SEG, and OSEG use SANA attention layer 10; PAG uses layer 8.
For the latest PAG parameters, only CFG 3.5 and 4 have completed DPG100 runs.
The comparison tiles leave the third SANA PAG cell empty, without substituting older parameters.
The original September 30 OFAT and the first DPG100 runs retain their historical
CFG++ `current` value `w=0.7`; the first DPG100 `plus30` row used `w=0.91`.
The first DPG100 TCFG `current` row used CFG 6; its `plus30` row used CFG 7.8.

## Visual smoke

From this directory on the cluster:

```bash
export SANA_PATH=/home/assergievskii/models/SANA1.5_1.6B_1024px_diffusers
export SANA_SMOKE_OUTPUT=/home/assergievskii/inference_sana/outputs/sana_smoke_20260928
sbatch --export=ALL,SANA_PATH,SANA_SMOKE_OUTPUT tools/sana_smoke.sbatch
```

One V100 job generates 40 images and `grid.png`: ten methods by four fixed prompts,
with seed 0, 20 steps, and 1024 × 1024 pixels.

## Parameter sweep

The sweep compares eight methods (`cfgpp`, `cfg0s`, `apg`, `tcfg`, `pag`, `sag`,
`seg`, `oseg`). Each method has its own five prompts and six rows: the SANA
settings current on 2026-09-28, numerical settings from the FLUX configs, and
four new points. The historical first row is frozen in the script so the
completed sweep remains reproducible after selecting the settings above.
FLUX attention layer names do not map to SANA, so every attention method keeps
SANA layer 10. CFG++ uses `cfgpp_w` for its effective guidance strength; its
pipeline `guidance_scale` stays at 4.5 to enable both prediction branches.
The parameter rows are search points, not established optima for SANA.

```bash
export SANA_PATH=/home/assergievskii/models/SANA1.5_1.6B_1024px_diffusers
export SANA_SWEEP_OUTPUT=/home/assergievskii/inference_sana/outputs/sana_sweep_20260928
sbatch --export=ALL,SANA_PATH,SANA_SWEEP_OUTPUT tools/sana_sweep.sbatch
```

One V100 job generates 240 images and eight tiles in `tiles/`, each with five
prompts across and six parameter sets down. All rows use seed 0, 20 steps,
and 1024 × 1024 pixels. `manifest.json` records every prompt and setting;
completed images are reused if the same job needs restarting.

## One-factor sweep at native 1024 px (2026-09-30)

`tools/sana_ofat.py` fixes the historical September 30 SANA settings and varies one
effective parameter at a time. CFG++ varies `cfgpp_w`, while its pipeline CFG
scale stays at 4.5. APG eta and TCFG rank stay fixed. PAG, SAG, SEG, and OSEG
also compare attention layers 9, 11, and 9–11 against the selected layer 10.
Each method has seven dedicated prompts, seed 0, 20 steps, and 1024 × 1024
generation, matching the SANA 1.5 checkpoint. Nine independent V100 jobs
produce 441 images in total. The earlier 512 px run in `sana_ofat_20260930`
was stopped because that generation resolution degraded results.

```bash
export SANA_PATH=/home/assergievskii/models/SANA1.5_1.6B_1024px_diffusers
export SANA_OFAT_OUTPUT=/home/assergievskii/inference_sana/outputs/sana_ofat_20260930_1024
for method in cfg cfgpp cfg0s apg tcfg pag sag seg oseg; do
  sbatch --job-name="sana-ofat-$method" --export=ALL,SANA_PATH,SANA_OFAT_OUTPUT \
    tools/sana_ofat.sbatch "$method"
done
```

Each method directory has `manifest.json`, lossless 1024 px PNGs in `images/`,
512 px JPEGs resized after generation in `preview/`, and one `tile.jpg`.
Copy only `preview/`, `tile.jpg`, and `manifest.json` to the Mac output folder
to limit local size.

## DPG subset: 100 prompts, three guidance strengths

`tools/sana_dpg100.py` freezes one random subset of 100 DPG prompts (selection
seed 0) in `experiments/sana_dpg100_20261001/prompts.json`. The nine methods
except `no_cfg` each use the September 30 settings and one scale 30% lower/higher.
CFG++ changes its effective `cfgpp_w` instead of the external CFG scale.

Copy the frozen manifest to the cluster output root, then run `submit` from the
isolated `inference_sana` checkout. It records all 27 Slurm IDs in `jobs.json`;
repeating `submit` skips recorded jobs. Use `--dry-run` for a static preview.
Each job uses one V100 to generate 100 native 1024 px PNGs, verifies them,
then evaluates the same images with the local mPLUG DPG scorer. If generation
is incomplete, DPG evaluation does not start. Each run has a `run.json`, PNGs,
512 px JPEG previews, per-prompt DPG scores, and `summary.json`.
The `status` command checks image dimensions, scores, manifests, and all 27
summaries; `--strict` exits nonzero until the full experiment is complete.

```bash
export SANA_PATH=/home/assergievskii/models/SANA1.5_1.6B_1024px_diffusers
export SANA_DPG_OUTPUT=/home/assergievskii/inference_sana/outputs/sana_dpg100_20261001
export SANA_DPG_MANIFEST=$SANA_DPG_OUTPUT/prompts.json
PYTHONPATH=. ~/_.venv/.venv/bin/python tools/sana_dpg100.py submit \
  --manifest "$SANA_DPG_MANIFEST" --model-path "$SANA_PATH" \
  --output-root "$SANA_DPG_OUTPUT"
```

This is a 100-prompt, one-image-per-prompt comparison, not the full official
DPG-Bench protocol (which recommends four images per prompt).

The October 2 follow-up reuses exactly the same 100 prompts. Its first four jobs run
CFG++ at `w=1.092` (20% above the newly selected `w=0.91`) and CFG-Zero* at
`zero_steps=1` with CFG `3.15`, `4.5`, and `5.85`. Other settings, seed, image
size, generation steps, and DPG scoring remain the same. Results go to
`outputs/sana_dpg100_followup_20261002/`.
The fifth job tests TCFG at CFG `9.36`, 20% above its newly selected CFG `7.8`,
with `tcfg_rank=1`.

## Benchmark runs

`cfgbench` now accepts `--model sana` with `--attend off` and the ten classical
methods. For example:

```bash
~/_.venv/.venv/bin/python -m cfgbench run --model sana --method cfg --attend off \
  --benchmark geneval --stage generate --walltime 4:00:00
```

For TIIF, set `TIIF_ROOT` to the official TIIF-Bench checkout and `TIIF_JUDGE` to
local Qwen2.5-VL-7B-Instruct weights before creating or validating a run. The
judge path is fixed in the run fingerprint and checked on validation workers.
This local 7B judge is an alternate evaluation protocol, so its scores should
be reported separately from official TIIF scores.
