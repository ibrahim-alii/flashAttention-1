#!/usr/bin/env python3
"""Append a human-readable, labeled benchmark result to OPTIMIZATION_RESULTS.md."""

from __future__ import annotations

import argparse
import csv
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "results" / "bench.csv"
DEFAULT_LOG = ROOT / "OPTIMIZATION_RESULTS.md"
KEY_FIELDS = ("kernel", "B", "H", "N", "d", "causal", "dtype")
REQUIRED_FIELDS = {
    *KEY_FIELDS, "warmup_iters", "benchmark_iters", "median_ms", "min_ms",
    "p90_ms", "gflops", "gpu", "cuda_version", "git_commit", "label",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="label just recorded in the benchmark CSV")
    parser.add_argument("--summary", required=True, help="what changed")
    parser.add_argument("--why", required=True, help="why the result likely improved or regressed")
    parser.add_argument("--baseline", help="prior label to compare against")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"no benchmark CSV at {path}; run scripts/bench.ps1 <label> first")
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not REQUIRED_FIELDS.issubset(rows[0]):
        raise SystemExit(f"{path} has an older schema; re-baseline before recording results")
    return rows


def latest(rows: list[dict[str, str]], label: str) -> dict[tuple[str, ...], dict[str, str]]:
    picked: dict[tuple[str, ...], dict[str, str]] = {}
    for row in rows:
        if row["label"] == label:
            picked[tuple(row[field] for field in KEY_FIELDS)] = row
    if not picked:
        raise SystemExit(f"label {label!r} is absent from the CSV")
    return picked


def shape(row: dict[str, str]) -> str:
    causal = ", causal" if row["causal"] == "1" else ""
    return f"B={row['B']} H={row['H']} N={row['N']} d={row['d']}{causal}"


def main() -> int:
    args = parse_args()
    current = latest(load_rows(args.csv), args.label)
    baseline = latest(load_rows(args.csv), args.baseline) if args.baseline else None
    if baseline:
        if set(current) != set(baseline):
            raise SystemExit("cannot compare: benchmark variants or shapes differ")
        for key in current:
            for field in ("gpu", "cuda_version", "warmup_iters", "benchmark_iters"):
                if current[key][field] != baseline[key][field]:
                    raise SystemExit(f"cannot compare: {field} differs for {current[key]['kernel']}")

    first = next(iter(current.values()))
    lines = [
        f"\n## {args.label} — {date.today().isoformat()}\n",
        f"**Change:** {args.summary}\n",
        f"**Interpretation:** {args.why}\n",
        f"**Environment:** {first['gpu']}, CUDA {first['cuda_version']}, commit `{first['git_commit']}`. ",
        f"Suite warmup/timed iterations: {first['warmup_iters']}/{first['benchmark_iters']}.\n",
        "| Variant | Shape | Median | Min | P90 | GFLOP/s | Delta vs baseline |\n",
        "|---|---|---:|---:|---:|---:|---:|\n",
    ]
    for key in sorted(current):
        row = current[key]
        delta = "—"
        if baseline:
            old_ms = float(baseline[key]["median_ms"])
            new_ms = float(row["median_ms"])
            delta = f"{100.0 * (new_ms - old_ms) / old_ms:+.1f}%"
        lines.append(
            f"| {row['kernel']} | {shape(row)} | {float(row['median_ms']):.3f} ms | "
            f"{float(row['min_ms']):.3f} ms | {float(row['p90_ms']):.3f} ms | "
            f"{float(row['gflops']):.2f} | {delta} |\n"
        )
    if baseline:
        lines.append(f"\nNegative delta means faster. Baseline label: `{args.baseline}`.\n")
    with args.log.open("a", encoding="utf-8", newline="\n") as handle:
        handle.writelines(lines)
    print(f"Recorded {args.label!r} in {args.log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
