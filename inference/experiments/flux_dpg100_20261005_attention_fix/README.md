# FLUX DPG100: attention kwarg repair

Repeat only PAG, SAG, SEG and OSEG: 4 methods × 3 unchanged CFG values = 12 jobs.
Keep the 15 valid CFG/CFG++/CFG-Zero*/APG/TCFG results from the first run.

The first run passed spatial guidance arguments through `**kwargs`. Diffusers
filters processor arguments by their explicit names, so SAG recorded no attention
and PAG/SEG/OSEG perturbations were inactive. The fix wraps spatial values in an
explicit `guidance_kwargs` argument in both joint and parallel processors.
The method formulas, scales, layers, prompts, seed, precision and step count stay
the same. Original code and results remain available in the first experiment.

`prompts.json` matches the original frozen DPG100 manifest byte for byte.
`plan.json` freezes the corrected runtime; it lists all 27 configurations, while
the submit/status commands below select only the 12 affected variants.

Cluster checkout: `/home/assergievskii/inference_flux_attention_fix/`.
Results:
`/home/assergievskii/inference_flux_attention_fix/outputs/flux_dpg100_20261005_attention_fix/`.
Each job requests one V100, 6 CPU, 12 hours; 100 images, 30 steps, FP16, 1024×1024,
seed 0, followed by complete-image verification and DPG validation.

```bash
cd /home/assergievskii/inference_flux_attention_fix
export PYTHONPATH="$PWD"
python=$HOME/_.venv/.venv/bin/python
"$python" tools/flux_dpg100.py submit \
  --manifest experiments/flux_dpg100_20261005_attention_fix/prompts.json \
  --plan experiments/flux_dpg100_20261005_attention_fix/plan.json \
  --output-root outputs/flux_dpg100_20261005_attention_fix \
  --methods pag sag seg oseg

"$python" tools/flux_dpg100.py status \
  --manifest experiments/flux_dpg100_20261005_attention_fix/prompts.json \
  --plan experiments/flux_dpg100_20261005_attention_fix/plan.json \
  --output-root outputs/flux_dpg100_20261005_attention_fix \
  --methods pag sag seg oseg --strict
```
