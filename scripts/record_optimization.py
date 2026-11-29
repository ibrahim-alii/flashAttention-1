#!/usr/bin/env python3
"""append a brief result and picture to OPTIMIZATION_RESULTS.md."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from compare import SUITE, compare_environments, load_rows, validate_suite


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "results" / "bench.csv"
DEFAULT_LOG = ROOT / "OPTIMIZATION_RESULTS.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="label just recorded in the benchmark CSV")
    parser.add_argument("--summary", required=True, help="short, descriptive entry heading")
    parser.add_argument("--why", required=True, help="measured result and interpretation")
    parser.add_argument("--picture", required=True, type=Path, help="chart or nsight screenshot to embed")
    parser.add_argument("--baseline", help="prior label to compare against")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.picture.is_file():
        raise SystemExit(f"picture not found: {args.picture}")
    rows = load_rows(args.csv)
    current = validate_suite(rows, args.label)
    baseline = validate_suite(rows, args.baseline) if args.baseline else None
    if baseline:
        compare_environments(args.csv, args.baseline, args.label)
        for key in current:
            for field in ("gpu", "cuda_version"):
                if current[key][field] != baseline[key][field]:
                    raise SystemExit(f"cannot compare: {field} differs for {current[key]['kernel']}")

    lines = [
        f"\n## {args.summary}\n\n",
        f"{args.why}\n\n",
        "| case | naive, ms | fa1, ms | fa2, ms |\n",
        "|---|---:|---:|---:|\n",
    ]
    for b, h, n, d, causal, _, _ in SUITE:
        cells = [f"n={n} d={d}" + (" causal" if causal else "")]
        for kernel in ("naive", "flash_v1", "flash_v2"):
            key = (kernel, str(b), str(h), str(n), str(d), str(int(causal)), "fp32")
            new_ms = float(current[key]["median_ms"])
            cell = f"{new_ms:.3f}"
            if baseline:
                old_ms = float(baseline[key]["median_ms"])
                cell += f" ({100.0 * (new_ms - old_ms) / old_ms:+.1f}%)"
            cells.append(cell)
        lines.append("| " + " | ".join(cells) + " |\n")
    if baseline:
        lines.append(f"\nnegative delta means faster. baseline label: `{args.baseline}`.\n")
    picture = Path(os.path.relpath(args.picture.resolve(), args.log.parent.resolve())).as_posix()
    directory = args.csv.parent if args.csv.parent.name == args.label else args.csv.parent / args.label
    data_file = directory / "bench.csv"
    if not data_file.is_file():
        data_file = args.csv
    data = Path(os.path.relpath(data_file.resolve(), args.log.parent.resolve())).as_posix()
    lines.append(f"\n![profile evidence](<{picture}>)\n\n[data](<{data}>); run `{args.label}`.\n")
    with args.log.open("a", encoding="utf-8", newline="\n") as handle:
        handle.writelines(lines)
    print(f"Recorded {args.label!r} in {args.log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
