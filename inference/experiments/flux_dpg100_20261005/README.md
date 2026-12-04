# FLUX DPG100, 5 October 2026

## Result validity after the first run

CFG, CFG++, CFG-Zero*, APG and TCFG completed all 15 jobs successfully.
SAG failed before saving its first image. PAG, SEG and OSEG completed, but
Diffusers filtered out their guidance spatial kwargs, so their perturbations
were inactive. Those nine completed results must not be used as guidance scores.

The original runtime is preserved under `runtime/`; `validity.json` records
all affected job IDs. Corrected PAG/SAG/SEG/OSEG results are generated separately
in `flux_dpg100_20261005_attention_fix`, with the same prompts and parameters.

27 independent jobs: one method/variant per job, generation followed by DPG
validation on the same V100. No `no_cfg` or extra control runs.

- Model: `black-forest-labs/FLUX.2-klein-base-4B`, revision
  `a3b4f4849157f664bdbc776fd7453c2783562f4d`.
- Active composable FLUX pipeline, `attend=off`, FP16, 30 steps, seed 0,
  one 1024×1024 PNG per prompt. JPEG previews are resized to 512×512 afterward.
- `prompts.json` is a byte-for-byte copy of the frozen SANA DPG100 selection,
  SHA256 `2db8634aa3b1230fa56cd35a62532bd035927303d4a4d6fc55e2b19af456c87f`.
- Current parameters come from `configs/flux2_klein_base/`; SEG uses
  `seg_sigma10.yaml`, matching the active CLI. Only `guidance_scale` varies.
- `plan.json` freezes all 27 resolved configurations and runtime source hashes.
- Each job requests one V100, 6 CPU, a 12 hour limit. All 100 PNG must be valid
  before evaluation starts. Invalid images are regenerated and their old scores
  invalidated; valid images/scores are skipped on retry.

| Method | −30% | Current | +30% |
| --- | ---: | ---: | ---: |
| CFG | 4.9 | 7 | 9.1 |
| CFG++ | 0.84 | 1.2 | 1.56 |
| CFG-Zero* | 4.9 | 7 | 9.1 |
| APG | 7 | 10 | 13 |
| TCFG | 8.4 | 12 | 15.6 |
| PAG | 3.15 | 4.5 | 5.85 |
| SAG | 3.5 | 5 | 6.5 |
| SEG | 2.8 | 4 | 5.2 |
| OSEG | 2.8 | 4 | 5.2 |

Cluster checkout: `/home/assergievskii/inference_flux/`.
Results: `/home/assergievskii/inference_flux/outputs/flux_dpg100_20261005/`.
Every method/variant contains `run.json`, `images/`, `preview/`, `scores/`,
`evalwork/` and, after successful validation, `summary.json`.

```bash
cd /home/assergievskii/inference_flux
export PYTHONPATH="$PWD"
python=$HOME/_.venv/.venv/bin/python

"$python" tools/flux_dpg100.py submit \
  --manifest experiments/flux_dpg100_20261005/prompts.json \
  --plan experiments/flux_dpg100_20261005/plan.json \
  --output-root outputs/flux_dpg100_20261005

"$python" tools/flux_dpg100.py status \
  --manifest experiments/flux_dpg100_20261005/prompts.json \
  --plan experiments/flux_dpg100_20261005/plan.json \
  --output-root outputs/flux_dpg100_20261005 --strict
```

The submit command records every accepted job in `outputs/.../jobs.json` and
skips recorded configurations on repeat. This experiment uses one image per
prompt, matching the SANA subset protocol; the official DPG recommendation is
four images per prompt.
