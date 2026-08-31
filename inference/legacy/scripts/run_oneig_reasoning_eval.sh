#!/usr/bin/env bash
# Fast OneIG reasoning-only validation over already generated images.
#
# Intended to run on the cluster from the inference repo. It does not generate
# images: it creates manual eval shards from existing *_oneig outputs and
# submits one worker job per shard.

set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

PROMPTS=${ONEIG_REASONING_PROMPTS:-${ONEIG_REASON_PROMPTS:-all}}
PARTITION=${ONEIG_REASONING_PARTITION:-${ONEIG_REASON_PARTITION:-rocky}}
GPU_TYPE=${ONEIG_REASONING_GPU_TYPE:-${ONEIG_REASON_GPU_TYPE:-v100}}
GPUS=${ONEIG_REASONING_GPUS:-${ONEIG_REASON_GPUS:-1}}
CPUS=${ONEIG_REASONING_CPUS:-${ONEIG_REASON_CPUS:-6}}
WALLTIME=${ONEIG_REASONING_WALLTIME:-${ONEIG_REASON_WALLTIME:-01:20:00}}
PYTHON_BIN=${ONEIG_REASONING_PYTHON:-${ONEIG_REASON_PYTHON:-$HOME/_.venv/.venv/bin/python}}
if [[ "$PROMPTS" == "all" || "$PROMPTS" == "ALL" || "$PROMPTS" == "full" || "$PROMPTS" == "FULL" ]]; then
    PROMPT_SUFFIX=reasoning_all
else
    PROMPT_SUFFIX=reasoning${PROMPTS}
fi
SHARD_DIR=${ONEIG_REASONING_SHARD_DIR:-${ONEIG_REASON_SHARD_DIR:-outputs/_manual_shards/${PROMPT_SUFFIX}}}
HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

echo "== OneIG reasoning-only eval =="
echo "root:       $ROOT"
echo "prompts:    $PROMPTS"
echo "partition:  $PARTITION"
echo "gpus:       $GPU_TYPE x $GPUS"
echo "walltime:   $WALLTIME"
echo "python:     $PYTHON_BIN"
echo "shard dir:  $SHARD_DIR"
echo "HF_HOME:    $HF_HOME"

if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python executable not found or not executable: $PYTHON_BIN" >&2
    exit 1
fi

echo
echo "== Build manual reasoning shards =="
mkdir -p "$SHARD_DIR"
find "$SHARD_DIR" -maxdepth 1 -type f \
    \( -name "*_${PROMPT_SUFFIX}_eval.json" -o -name "*_${PROMPT_SUFFIX}_eval.sbatch" \) \
    -delete
"$PYTHON_BIN" - "$PROMPTS" "$SHARD_DIR" <<'PY'
import json
import sys
from pathlib import Path

raw_limit = sys.argv[1].strip().lower()
limit = None if raw_limit in {"all", "full"} else int(raw_limit)
suffix = "reasoning_all" if limit is None else f"reasoning{limit}"
shard_dir = Path(sys.argv[2])
base = Path("outputs")
shard_dir.mkdir(parents=True, exist_ok=True)

written = 0
found = 0
for campaign in sorted(base.glob("*_oneig")):
    selected = []
    first = None
    sidecars = sorted(campaign.glob("*/*/oneig/reasoning/*/sample_0.json"))
    for sidecar in sidecars:
        try:
            row = json.loads(sidecar.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if (
            row.get("bench") != "oneig"
            or row.get("category") != "reasoning"
            or row.get("sample_idx") != 0
        ):
            continue

        item_id = row.get("item_id")
        if not item_id:
            continue
        model, config, bench, category, prompt_id, sample = item_id.split("/")
        image = sidecar.with_suffix(".png")
        if image.is_file():
            selected.append((item_id, bool(row.get("metrics"))))
            first = first or (model, config)

    if limit is not None:
        selected = selected[:limit]
        if len(selected) < limit:
            print(f"SKIP {campaign.name}: only {len(selected)} generated reasoning items")
            continue
    elif not selected:
        print(f"SKIP {campaign.name}: no generated reasoning items")
        continue

    found += 1
    item_ids = [item_id for item_id, _ in selected]
    done = sum(is_done for _, is_done in selected)
    pending = len(item_ids) - done
    if pending == 0:
        print(f"DONE {campaign.name}: {done}/{len(item_ids)} already evaluated")
        continue

    model, config = first
    shard = {
        "model": model,
        "config": config,
        "bench": "oneig",
        "phase": "eval",
        "item_ids": item_ids,
        "campaign_out": str(campaign.resolve()),
        "category": "reasoning",
        "seed": 0,
        "verbose": False,
    }
    out = shard_dir / f"{campaign.name}_{suffix}_eval.json"
    out.write_text(json.dumps(shard, ensure_ascii=False, indent=2))
    print(f"WROTE {out}: {len(item_ids)} total, {done} done, {pending} pending")
    written += 1

if found == 0:
    raise SystemExit("no reasoning eval shards were written")
if written == 0:
    print("all generated reasoning items are already evaluated")
PY

echo
echo "== Submit reasoning eval workers =="
for shard in "$SHARD_DIR"/*_"${PROMPT_SUFFIX}"_eval.json; do
    [[ -e "$shard" ]] || continue
    name=$(basename "$shard" .json)
    job_script="$SHARD_DIR/${name}.sbatch"
    cat > "$job_script" <<EOF
#!/usr/bin/env bash
#SBATCH -p $PARTITION
#SBATCH --gres=gpu:${GPU_TYPE}:${GPUS}
#SBATCH -c $CPUS
#SBATCH -t $WALLTIME
#SBATCH -J $name
#SBATCH -o $SHARD_DIR/${name}.%j.out

set -euo pipefail
source /etc/profile.d/modules.sh 2>/dev/null || true
module purge 2>/dev/null || true
module load gnu14/14.1
GXX_LIB=\$(g++ -print-file-name=libstdc++.so.6 2>/dev/null || true)
if [ -n "\$GXX_LIB" ] && [ -f "\$GXX_LIB" ]; then
    export LD_LIBRARY_PATH="\$(dirname "\$GXX_LIB"):\${LD_LIBRARY_PATH:-}"
fi
source "$HOME/_.venv/.venv/bin/activate"
cd "$ROOT"
export TMPDIR=/tmp/assergievskii/oneig_reasoning${PROMPTS}_\$SLURM_JOB_ID
mkdir -p "\$TMPDIR"
unset ONEIG_HF_HOME CFG_HF_HOME
export HF_HOME=$HF_HOME
mkdir -p "\$HF_HOME"
export HF_HUB_DISABLE_XET=1
"$PYTHON_BIN" scripts/patch_oneig_reasoning_v100.py --prepare-code
"$PYTHON_BIN" -m cfgbench.cli worker --shard "$shard"
EOF
    sbatch "$job_script"
done

echo
echo "== Active jobs =="
squeue -u assergievskii || true

echo
echo "Logs: $SHARD_DIR/*.out"
echo "Summaries after jobs finish:"
echo "  for d in outputs/*_oneig; do echo \"### \$d\"; cat \"\$d/flux2_klein_base\"/*/oneig/reasoning/_summary.json 2>/dev/null || true; done"
