#!/usr/bin/env bash
# Download FLUX cfgbench per-prompt metrics without copying generated images.

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)

REMOTE=${1:-${CFGBENCH_REMOTE:-}}
REMOTE_ROOT=${2:-${CFGBENCH_REMOTE_ROOT:-inference}}
LOCAL_ROOT=${3:-${CFGBENCH_SCORE_ROOT:-$REPO_ROOT/results/per_prompt}}
REMOTE_ONEIG_ROOT=${CFGBENCH_ONEIG_ROOT:-OneIG-Benchmark}

if [[ -z "$REMOTE" ]]; then
    cat >&2 <<'EOF'
Usage:
  sync_per_prompt_scores.sh USER@HOST [REMOTE_INFERENCE_ROOT] [LOCAL_ROOT]

Examples:
  sync_per_prompt_scores.sh user@login.cluster
  CFGBENCH_REMOTE=user@login.cluster bash sync_per_prompt_scores.sh

REMOTE_INFERENCE_ROOT defaults to "inference" relative to the remote home.
LOCAL_ROOT defaults to <local-repo>/results/per_prompt.
Set CFGBENCH_ONEIG_ROOT if OneIG-Benchmark is not in the remote home.
EOF
    exit 2
fi

for command in ssh rsync; do
    if ! command -v "$command" >/dev/null 2>&1; then
        echo "required command not found: $command" >&2
        exit 1
    fi
done

mkdir -p "$LOCAL_ROOT"

methods=(no_cfg cfg cfgpp cfg0s apg tcfg sag seg oseg pag)
benches=(geneval dpg oneig)

rsync_args=(
    --archive
    --compress
    --prune-empty-dirs
)
for bench in "${benches[@]}"; do
    for method in "${methods[@]}"; do
        rsync_args+=("--include=/${method}_${bench}/")
    done
done
rsync_args+=(
    '--include=/runs/'
    '--exclude=/*/'
    '--exclude=*/_evalwork/***'
    '--exclude=*/logs/***'
    '--exclude=*/heartbeats/***'
    '--include=*/'
    '--include=sample_*.json'
    '--include=_summary.json'
    '--include=run.json'
    '--include=manifest.jsonl'
    '--include=status.json'
    '--exclude=*'
)

synced=0
remote_outputs="${REMOTE_ROOT%/}/outputs"
printf -v remote_outputs_q '%q' "$remote_outputs"
if ssh "$REMOTE" "test -d $remote_outputs_q"; then
    echo "sync cfgbench per-prompt scores"
    rsync "${rsync_args[@]}" \
        "$REMOTE:$remote_outputs/" \
        "$LOCAL_ROOT/"
    synced=$((synced + 1))
else
    echo "warning: cfgbench outputs not found: $remote_outputs" >&2
fi

metadata_dir="$LOCAL_ROOT/_metadata/oneig"
mkdir -p "$metadata_dir"
for relative in OneIG-Bench.csv scripts/text/text_content.csv; do
    remote_file="${REMOTE_ONEIG_ROOT%/}/$relative"
    printf -v remote_file_q '%q' "$remote_file"
    if ssh "$REMOTE" "test -f $remote_file_q"; then
        echo "sync OneIG metadata: $relative"
        rsync --archive --compress "$REMOTE:$remote_file" "$metadata_dir/$(basename "$relative")"
    else
        echo "warning: missing OneIG metadata: $remote_file" >&2
    fi
done

if [[ $synced -eq 0 ]]; then
    echo "no campaign directories were found under $REMOTE_ROOT/outputs" >&2
    exit 1
fi

echo
echo "Synced FLUX per-prompt metrics to: $LOCAL_ROOT"
echo "Only metric JSON files and OneIG metadata were transferred."
