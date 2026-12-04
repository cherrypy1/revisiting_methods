# FLUX DPG100: individual pipelines, CFG +/-25%

27 independent jobs, 9 methods (no no_cfg). Each uses its original pipeline from YAML; source hashes are frozen in plan.json. All nine method files were verified byte-for-byte against HEAD. The shared pipeline is absent from the deployed runtime.

Same 100 DPG prompts, selection seed 0, generation seed 0, 30 steps, FP16, 1024x1024. Every job generates 100 PNG, checks completeness, then performs DPG validation; JPEG previews are created afterwards from generated PNG. One V100, 6 CPU, 12 hours.

Cluster code: /home/assergievskii/inference_flux_individual/
Cluster output: /home/assergievskii/inference_flux_individual/outputs/flux_dpg100_individual_20261005/

Preceding jobs 4377132-4377143 were cancelled; previous output and logs are preserved. New images/scores are isolated from historical experiments.

Checks: 8 CPU regression tests passed (model loading mocked), Python/Bash syntax checked, all 27 settings checked against requested scales. No additional GPU control job was submitted. jobs.json records actual submission IDs.
