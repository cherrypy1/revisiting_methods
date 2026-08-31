#!/bin/bash
#SBATCH --job-name=guidance_bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#
# Positional examples from ~/cfg_evaluation:
#   sbatch scripts/slurm_job.sh generate flux2_klein_base all cfg
#   sbatch scripts/slurm_job.sh validate flux2_klein_base all cfg
#   sbatch scripts/slurm_job.sh generate smoke_test flux2_klein_base all cfg
#   sbatch scripts/slurm_job.sh smoke_test flux2_klein_base all cfg
#
# Env example:
#   sbatch --export=ALL,STAGE=generate,MODE=validation,MODEL=flux2_klein_base,BENCHES="geneval dpg",METHODS="cfg pag" scripts/slurm_job.sh

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$HOME/cfg_evaluation}
MODULES=${MODULES:-gnu14/14.1}
STAGE=${STAGE:-run}
MODE=${MODE:-validation}
PYTHON=${PYTHON:-python3}

module purge
for mod in $MODULES; do
    module load "$mod"
done

cd "$PROJECT_ROOT"

usage() {
    cat <<'USAGE'
Usage:
  sbatch scripts/slurm_job.sh [generate|validate|run] [smoke_test|validation|evaluation|full_test] <model> <bench...> <method...> [-- extra args]

Examples:
  sbatch scripts/slurm_job.sh generate flux2_klein_base all cfg
  sbatch scripts/slurm_job.sh validate smoke_test flux2_klein_base all cfg
  sbatch scripts/slurm_job.sh smoke_test flux2_klein_base all cfg
USAGE
}

run_eval() {
    local stage=$1
    local mode=$2
    local model=$3
    shift 3

    local benches=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            geneval|oneig|dpg|all)
                benches+=("$1")
                shift
                ;;
            *)
                break
                ;;
        esac
    done

    local methods=()
    local extra=()
    while [[ $# -gt 0 ]]; do
        if [[ "$1" == "--" ]]; then
            shift
            extra=("$@")
            break
        fi
        methods+=("$1")
        shift
    done

    if [[ ${#benches[@]} -eq 0 || ${#methods[@]} -eq 0 ]]; then
        usage >&2
        exit 2
    fi

    local cmd=(
        "$PYTHON" scripts/evaluate.py
        --stage "$stage"
        --mode "$mode"
        --model "$model"
        --benches "${benches[@]}"
        --methods "${methods[@]}"
    )
    if [[ -n "${RUN_TAG:-}" ]]; then
        cmd+=(--run-tag "$RUN_TAG")
    fi
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        cmd+=(--dry-run)
    fi
    if [[ "${KEEP_GOING:-0}" == "1" ]]; then
        cmd+=(--keep-going)
    fi
    if [[ ${#extra[@]} -gt 0 ]]; then
        cmd+=(-- "${extra[@]}")
    elif [[ -n "${EXTRA_ARGS:-}" ]]; then
        # shellcheck disable=SC2206
        local env_extra=($EXTRA_ARGS)
        cmd+=(-- "${env_extra[@]}")
    fi

    exec "${cmd[@]}"
}

if [[ $# -gt 0 ]]; then
    case "$1" in
        generate|validate|run)
            STAGE=$1
            shift
            ;;
    esac
    case "${1:-}" in
        smoke_test|validation|evaluation|full_test)
            MODE=$1
            shift
            ;;
    esac

    if [[ $# -lt 3 ]]; then
        usage >&2
        exit 2
    fi
    run_eval "$STAGE" "$MODE" "$@"
else
    MODEL=${MODEL:?"MODEL env var required"}
    BENCHES=${BENCHES:?"BENCHES env var required, e.g. BENCHES='geneval dpg' or BENCHES=all"}
    METHODS=${METHODS:?"METHODS env var required, e.g. METHODS='cfg pag'"}
    # shellcheck disable=SC2086
    run_eval "$STAGE" "$MODE" "$MODEL" $BENCHES $METHODS
fi
