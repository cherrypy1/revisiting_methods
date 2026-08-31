#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
TARGET=${1:-validation}
GENEVAL_ROOT=${GENEVAL_ROOT:-$PROJECT_ROOT/geneval-bench}
ONEIG_ROOT=${ONEIG_ROOT:-$PROJECT_ROOT/OneIG-Benchmark}
DPG_ROOT=${DPG_ROOT:-$PROJECT_ROOT/ELLA}
GENEVAL_CREATE_N=${GENEVAL_CREATE_N:-100}
GENEVAL_VALIDATION_PER_TAG=${GENEVAL_VALIDATION_PER_TAG:-5}
ONEIG_VALIDATION_PER_CATEGORY=${ONEIG_VALIDATION_PER_CATEGORY:-6}
DPG_VALIDATION_TOTAL=${DPG_VALIDATION_TOTAL:-30}
PROMPT_SEED=${PROMPT_SEED:-42}
PROMPT_ROOT=${PROMPT_ROOT:-$PROJECT_ROOT/prompts}

if [[ "$TARGET" == "evaluation" ]]; then
    TARGET=validation
fi
case "$TARGET" in
    smoke_test|validation|full_test|all) ;;
    *)
        echo "Usage: bash scripts/prepare_benchmarks.sh [smoke_test|validation|full_test|all]" >&2
        exit 2
        ;;
esac

clone_if_missing() {
    local repo=$1
    local dst=$2
    if [[ -d "$dst/.git" ]]; then
        echo "[prepare] already exists: $dst"
    else
        echo "[prepare] cloning $repo -> $dst"
        git clone "$repo" "$dst"
    fi
}

link_file() {
    local src=$1
    local dst=$2
    mkdir -p "$(dirname "$dst")"
    rm -f "$dst"
    ln -s "$src" "$dst"
}

link_dir() {
    local src=$1
    local dst=$2
    mkdir -p "$(dirname "$dst")"
    rm -rf "$dst"
    ln -s "$src" "$dst"
}

cd "$PROJECT_ROOT"
mkdir -p "$PROMPT_ROOT"

clone_if_missing https://github.com/djghosh13/geneval.git "$GENEVAL_ROOT"
clone_if_missing https://github.com/OneIG-Bench/OneIG-Benchmark.git "$ONEIG_ROOT"
clone_if_missing https://github.com/TencentQQGYLab/ELLA.git "$DPG_ROOT"

GENEVAL_FULL=$GENEVAL_ROOT/prompts/evaluation_metadata.jsonl
if [[ ! -f "$GENEVAL_FULL" ]]; then
    echo "[prepare] creating full GenEval metadata"
    python scripts/prompts/create_prompts.py --seed "$PROMPT_SEED" -n "$GENEVAL_CREATE_N" -o "$GENEVAL_ROOT/prompts"
fi

ONEIG_CSV_FULL=$ONEIG_ROOT/OneIG-Bench.csv
DPG_CSV_FULL=${DPG_CSV_FULL:-}
if [[ -z "$DPG_CSV_FULL" ]]; then
    DPG_CSV_FULL=$(find "$DPG_ROOT/dpg_bench" -maxdepth 2 -type f -name "*dpg*.csv" | head -n 1)
fi
if [[ -z "$DPG_CSV_FULL" || ! -f "$DPG_CSV_FULL" ]]; then
    echo "[prepare] DPG csv not found under $DPG_ROOT/dpg_bench" >&2
    exit 1
fi

if [[ "$TARGET" == "smoke_test" || "$TARGET" == "all" ]]; then
    python scripts/prompts/prepare_smoke_prompts.py \
        --geneval-input "$GENEVAL_FULL" \
        --oneig-input-csv "$ONEIG_CSV_FULL" \
        --dpg-input-csv "$DPG_CSV_FULL" \
        --dpg-input-prompts-dir "$DPG_ROOT/dpg_bench/prompts" \
        --output-root "$PROMPT_ROOT/smoke_test" \
        --seed "$PROMPT_SEED"
fi

if [[ "$TARGET" == "validation" || "$TARGET" == "all" ]]; then
    GENEVAL_VALIDATION=$PROMPT_ROOT/validation/geneval.jsonl
    ONEIG_VALIDATION=$PROMPT_ROOT/validation/oneig.csv
    DPG_VALIDATION_ROOT=$PROMPT_ROOT/validation/dpg

    python scripts/prompts/prepare_geneval_prompts.py \
        --input "$GENEVAL_FULL" \
        --output "$GENEVAL_VALIDATION" \
        --per-tag "$GENEVAL_VALIDATION_PER_TAG" \
        --seed "$PROMPT_SEED"
    python scripts/prompts/prepare_oneig_prompts.py \
        --input-csv "$ONEIG_CSV_FULL" \
        --output-csv "$ONEIG_VALIDATION" \
        --per-category "$ONEIG_VALIDATION_PER_CATEGORY" \
        --seed "$PROMPT_SEED"
    python scripts/prompts/prepare_dpg_prompts.py \
        --input-csv "$DPG_CSV_FULL" \
        --input-prompts-dir "$DPG_ROOT/dpg_bench/prompts" \
        --output-csv "$DPG_VALIDATION_ROOT/dpg_bench.csv" \
        --output-prompts-dir "$DPG_VALIDATION_ROOT/prompts" \
        --total "$DPG_VALIDATION_TOTAL" \
        --seed "$PROMPT_SEED"

    link_file "$GENEVAL_VALIDATION" "$PROMPT_ROOT/evaluation/geneval.jsonl"
    link_file "$ONEIG_VALIDATION" "$PROMPT_ROOT/evaluation/oneig.csv"
    link_dir "$DPG_VALIDATION_ROOT" "$PROMPT_ROOT/evaluation/dpg"
fi

if [[ "$TARGET" == "full_test" ]]; then
    GENEVAL_FULL_LINK=$PROMPT_ROOT/full_test/geneval.jsonl
    ONEIG_FULL_LINK=$PROMPT_ROOT/full_test/oneig.csv
    DPG_FULL_ROOT=$PROMPT_ROOT/full_test/dpg
    link_file "$GENEVAL_FULL" "$GENEVAL_FULL_LINK"
    link_file "$ONEIG_CSV_FULL" "$ONEIG_FULL_LINK"
    link_file "$DPG_CSV_FULL" "$DPG_FULL_ROOT/dpg_bench.csv"
    link_dir "$DPG_ROOT/dpg_bench/prompts" "$DPG_FULL_ROOT/prompts"
fi

if [[ "${INSTALL_EVAL:-0}" == "1" ]]; then
    bash scripts/setup/install_geneval_eval.sh "$GENEVAL_ROOT"
    bash scripts/setup/install_dpg_eval.sh "$DPG_ROOT"
fi

if [[ "${INSTALL_ONEIG_EVAL:-0}" == "1" ]]; then
    bash scripts/setup/install_oneig_eval.sh "$ONEIG_ROOT"
fi

echo
echo "[prepare] done"
echo "export GENEVAL_ROOT=$GENEVAL_ROOT"
echo "export ONEIG_ROOT=$ONEIG_ROOT"
echo "export DPG_ROOT=$DPG_ROOT"
echo "prompt sets:"
[[ "$TARGET" == "smoke_test" || "$TARGET" == "all" ]] && echo "  smoke_test: $PROMPT_ROOT/smoke_test"
[[ "$TARGET" == "validation" || "$TARGET" == "all" ]] && echo "  validation: $PROMPT_ROOT/validation"
[[ "$TARGET" == "validation" || "$TARGET" == "all" ]] && echo "  evaluation alias: $PROMPT_ROOT/evaluation"
[[ "$TARGET" == "full_test" ]] && echo "  full_test: $PROMPT_ROOT/full_test"
