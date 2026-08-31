from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="Directory or file to zip.")
    parser.add_argument("--out", help="Output zip path. Default: <path>.zip")
    return parser.parse_args()


def zip_path(src, out=None):
    src = Path(src).expanduser().resolve()
    if out is None:
        out = src.with_suffix(".zip") if src.is_file() else src.with_name(src.name + ".zip")
    out = Path(out).expanduser().resolve()

    out.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if src.is_file():
            zf.write(src, src.name)
        else:
            for path in sorted(src.rglob("*")):
                if path.is_file() and path.resolve() != out:
                    zf.write(path, path.relative_to(src.parent))

    print(f"saved: {out}")
    return out


def main():
    args = parse_args()
    zip_path(args.path, args.out)


if __name__ == "__main__":
    main()
