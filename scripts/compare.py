#!/usr/bin/env python3
"""Compare two labeled runs from the self-contained benchmark CSV."""

import csv
import sys
from pathlib import Path


DEFAULT_CSV = Path(__file__).resolve().parents[1] / "results" / "bench.csv"
KEY_FIELDS = ("kernel", "B", "H", "N", "d", "causal", "dtype")
REQUIRED_FIELDS = {
    "kernel", "B", "H", "N", "d", "causal", "dtype", "warmup_iters",
    "benchmark_iters", "median_ms", "checksum", "gpu", "cuda_version",
    "git_commit", "label",
}


def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        sys.exit(f"no benchmark CSV at {path}; run scripts/bench.ps1 <label> first")
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not REQUIRED_FIELDS.issubset(rows[0]):
        sys.exit(f"{path} has an older schema; move it aside and re-baseline")
    return rows


def latest_label(rows: list[dict[str, str]], label: str) -> dict[tuple[str, ...], dict[str, str]]:
    picked: dict[tuple[str, ...], dict[str, str]] = {}
    for row in rows:
        if row["label"] == label:
            picked[tuple(row[field] for field in KEY_FIELDS)] = row
    return picked


def describe(key: tuple[str, ...]) -> str:
    kernel, b, h, n, d, causal, _ = key
    return f"{kernel:8s} B={b} H={h} N={n:5s} d={d:3s}{' causal' if causal == '1' else ''}"


def main() -> int:
    args = sys.argv[1:]
    if args in (["-h"], ["--help"]):
        print("usage: compare.py <old-label> <new-label> [--csv PATH]")
        return 0
    csv_path = DEFAULT_CSV
    if "--csv" in args:
        index = args.index("--csv")
        if index + 1 == len(args):
            sys.exit("--csv requires a path")
        csv_path = Path(args[index + 1])
        del args[index:index + 2]
    rows = load_rows(csv_path)
    if not args or args == ["--list"]:
        for label in dict.fromkeys(row["label"] for row in rows):
            print(label)
        return 0
    if len(args) != 2:
        sys.exit("usage: compare.py <old-label> <new-label> [--csv PATH]")
    old, new = latest_label(rows, args[0]), latest_label(rows, args[1])
    if not old or not new:
        sys.exit("one or both labels are absent; use --list")
    for field in ("gpu", "cuda_version"):
        old_values = {row[field] for row in old.values()}
        new_values = {row[field] for row in new.values()}
        if old_values != new_values:
            sys.exit(f"REFUSING TO COMPARE: {field} differs ({old_values} vs {new_values})")
    if set(old) != set(new):
        sys.exit("REFUSING TO COMPARE: variants or shapes differ between labels")
    for key in sorted(old):
        for field in ("warmup_iters", "benchmark_iters"):
            if old[key][field] != new[key][field]:
                sys.exit(f"REFUSING TO COMPARE: {describe(key)} has different {field}")

    print(f"{args[0]} -> {args[1]} (negative delta is faster)\n")
    for key in sorted(old):
        before, after = old[key], new[key]
        old_ms, new_ms = float(before["median_ms"]), float(after["median_ms"])
        delta = 100.0 * (new_ms - old_ms) / old_ms
        note = ""
        old_sum, new_sum = float(before["checksum"]), float(after["checksum"])
        if abs(old_sum) > 1e-12 and abs(old_sum - new_sum) / abs(old_sum) > 1e-3:
            note = " CHECKSUM CHANGED"
        print(f"{describe(key):42s} {old_ms:9.3f} -> {new_ms:9.3f} ms  {delta:+6.1f}%{note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
