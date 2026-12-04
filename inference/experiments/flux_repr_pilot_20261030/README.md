# FLUX representation pilot

The frozen experiment uses the nine separate FLUX.2 [klein] 4B pipelines with their
selected YAML settings, FP16, 1024×1024 pixels and 30 sampling steps. Eight random
prompts (selection seed 0) and four remaining prompts with the largest population
standard deviation across the nine existing current-method DPG scores form the
12-prompt manifest. Generation seeds 0 and 1 give 216 final images.

The observer wraps the original attention call and returns its original output.
It samples all 25 blocks at steps 1, 3, 8, 15, 23 and 30, keeping ordinary and
perturbation branches separate. Diagnostic attention uses post-normalization,
post-RoPE and post-perturbation Q/K, with the native mask and all keys in the
normalization. Spatial image queries use at most a 32×32 grid; block outputs are
pooled to 8×8. These diagnostics do not replace native attention computations.

Each alternative also runs the native sampler on a forced CFG trajectory. After
each native scheduler step, its next latent is replaced by the corresponding
saved CFG latent. This keeps SAG degradation and APG history internally
consistent along the imposed path. The replay does not produce a second scored
image. CFG's replay is its own trajectory.

`tools/flux_repr_pilot.py` provides `freeze`, `smoke`, `submit`, `run`, `status`
and `report`. A nine-method GPU smoke test must first verify exact native PNG
preservation and full observation coverage. Main submission creates a CFG job
and eight jobs depending on its success. Each job requests one V100, six CPUs
and 12 hours. PNGs and both traces must be complete before DPG evaluation.
Committed samples are reused; corrupt samples or scores are repaired on retry.

The isolated cluster checkout is `/home/assergievskii/inference_flux_repr/`.
Outputs are stored beneath `outputs/flux_repr_pilot_20261030/`. The final local
folder receives the frozen manifest, plan, job index, scores, plots, case tiles
and report. Large native PNGs and tensors remain on the cluster.

Code review is performed independently before GPU submission. CPU tests are in
`cfgbench/tests/test_flux_repr_pilot.py`. In addition to plots, the report checks
that clean conditional representations of the prediction-only methods coincide
on the imposed CFG path. Random prompts and selected disagreement cases are
reported separately. DPG associations are exploratory, not causal estimates.
