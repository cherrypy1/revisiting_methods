"""Create a random balanced OneIG CSV subset."""

from __future__ import annotations

import argparse
import collections
import csv
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prompts.generate_oneig import select_rows_for_category  # noqa: E402


DEFAULT_CATEGORIES = [
    "Anime_Stylization",
    "Portrait",
    "General_Object",
    "Text_Rendering",
    "Knowledge_Reasoning",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--per-category", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    src = Path(args.input_csv)
    dst = Path(args.output_csv)
    dst.parent.mkdir(parents=True, exist_ok=True)

    with src.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames

    if not fieldnames or "category" not in fieldnames:
        raise SystemExit(f"OneIG csv must contain a category column: {src}")

    by_category: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    wanted = set(args.categories)
    for row in rows:
        category = row.get("category", "")
        if category in wanted:
            by_category[category].append(row)

    chosen = []
    for category in args.categories:
        if len(by_category.get(category, [])) < args.per_category:
            count = len(by_category.get(category, []))
            raise SystemExit(f"not enough OneIG prompts for {category}: {count} < {args.per_category}")
        chosen.extend(select_rows_for_category(rows, category, args.per_category, args.seed))
    with dst.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(chosen)

    print(f"[oneig prompts] {len(chosen)} rows -> {dst}")
    for category in args.categories:
        print(f"  {category}: {args.per_category}")


if __name__ == "__main__":
    main()
