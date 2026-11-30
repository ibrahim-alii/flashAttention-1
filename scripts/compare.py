#!/usr/bin/env python3
"""Compare two labeled runs from the self-contained benchmark CSV."""

import csv
import math
import json
import sys
from pathlib import Path


DEFAULT_CSV = Path(__file__).resolve().parents[1] / "results" / "bench.csv"
KEY_FIELDS = ("kernel", "B", "H", "N", "d", "causal", "dtype")
ENVIRONMENT_FIELDS = {
    "gpu_identity", "cuda_compiler", "host_compiler", "cuda_architectures",
    "configuration", "sm_clock_mhz", "clock_lock_accepted",
}
# Match src/main.cu; validate the emitted rows so a suite change requires a new baseline.
SUITE = (
    (4, 8, 512, 64, False, 30, 100),
    (4, 8, 512, 64, True, 30, 100),
    (4, 8, 1024, 64, False, 20, 50),
    (4, 8, 2048, 64, False, 10, 20),
    (4, 8, 4096, 64, False, 5, 10),
    (4, 8, 2048, 64, True, 10, 20),
    (4, 8, 1024, 128, False, 10, 20),
)
REQUIRED_FIELDS = {
    "kernel", "B", "H", "N", "d", "causal", "dtype", "warmup_iters",
    "benchmark_iters", "median_ms", "min_ms", "p90_ms", "checksum", "gpu", "cuda_version",
    "git_commit", "label",
}


def load_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        sys.exit(f"no benchmark CSV at {path}; run scripts/bench.ps1 <label> first")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not REQUIRED_FIELDS.issubset(rows[0]):
        sys.exit(f"{path} has an older schema; move it aside and re-baseline")
    return rows


def validate_suite(rows: list[dict[str, str]], label: str) -> dict[tuple[str, ...], dict[str, str]]:
    picked: dict[tuple[str, ...], dict[str, str]] = {}
    for row in rows:
        if row["label"] == label:
            key = tuple(row[field] for field in KEY_FIELDS)
            if key in picked:
                sys.exit(f"REFUSING TO COMPARE: duplicate case in label {label!r}; use a fresh label")
            picked[key] = row
    expected = {
        (kernel, *(str(int(v)) for v in case[:5]), "fp32"): case[5:]
        for kernel in ("naive", "flash_v1", "flash_v2") for case in SUITE
    }
    if set(picked) != set(expected):
        sys.exit(f"REFUSING TO COMPARE: {label!r} must contain exactly the fixed {len(expected)} cases")
    for key, row in picked.items():
        if (int(row["warmup_iters"]), int(row["benchmark_iters"])) != expected[key]:
            sys.exit(f"REFUSING TO COMPARE: iteration counts differ for {describe(key)}")
        times = [float(row[field]) for field in ("min_ms", "median_ms", "p90_ms")]
        if not all(math.isfinite(t) and t > 0 for t in times) or times != sorted(times):
            sys.exit(f"REFUSING TO COMPARE: invalid timings for {describe(key)}")
    for field in ("gpu", "cuda_version", "git_commit"):
        if len({row[field] for row in picked.values()}) != 1:
            sys.exit(f"REFUSING TO COMPARE: mixed {field} within {label!r}")
    return picked


def describe(key: tuple[str, ...]) -> str:
    kernel, b, h, n, d, causal, _ = key
    return f"{kernel:8s} B={b} H={h} N={n:5s} d={d:3s}{' causal' if causal == '1' else ''}"


def load_gpu_samples(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        samples = list(csv.DictReader(handle, skipinitialspace=True))
    fields = ("clocks.current.sm [MHz]", "clocks.current.memory [MHz]", "utilization.gpu [%]")
    # stopping the sampler can interrupt its final csv row.
    if samples and any(not samples[-1].get(field) for field in fields):
        samples.pop()
    if any(not sample.get(field) for sample in samples for field in fields):
        sys.exit(f"REFUSING TO COMPARE: incomplete telemetry inside {path}")
    return samples


def compare_environments(csv_path: Path, old_label: str, new_label: str) -> None:
    environments = []
    memory_clocks = []
    for label in (old_label, new_label):
        directory = csv_path.parent if csv_path.parent.name == label else csv_path.parent / label
        path = directory / "environment.json"
        if not path.is_file():
            sys.exit(f"REFUSING TO COMPARE: missing {path}; rerun with scripts/bench.ps1")
        environment = json.loads(path.read_text(encoding="utf-8-sig"))
        if not ENVIRONMENT_FIELDS.issubset(environment) or any(
            environment[field] in (None, "") for field in ENVIRONMENT_FIELDS
        ):
            sys.exit(f"REFUSING TO COMPARE: incomplete environment metadata for {label!r}")
        if environment.get("clock_lock_accepted") is not True:
            sys.exit(f"REFUSING TO COMPARE: {label!r} used dynamic clocks")
        telemetry = directory / "gpu-samples.csv"
        if not telemetry.is_file():
            sys.exit(f"REFUSING TO COMPARE: missing telemetry for {label!r}")
        active = [row for row in load_gpu_samples(telemetry)
                  if int(row["utilization.gpu [%]"].split()[0]) >= 90]
        if not active:
            sys.exit(f"REFUSING TO COMPARE: no active GPU samples for {label!r}")
        target = environment["sm_clock_mhz"]
        if any(abs(int(row["clocks.current.sm [MHz]"].split()[0]) - target) > max(15, target * .02)
               for row in active):
            sys.exit(f"REFUSING TO COMPARE: {label!r} did not sustain the requested SM clock")
        clocks = {row["clocks.current.memory [MHz]"] for row in active}
        if len(clocks) != 1:
            sys.exit(f"REFUSING TO COMPARE: memory clock changed during {label!r}")
        memory_clocks.append(clocks)
        environments.append(environment)
    if environments[0] != environments[1]:
        sys.exit("REFUSING TO COMPARE: hardware, driver, compiler, build configuration, or requested clocks differ")
    if memory_clocks[0] != memory_clocks[1]:
        sys.exit("REFUSING TO COMPARE: observed memory clocks differ")


def main() -> int:
    args = sys.argv[1:]
    if args in (["-h"], ["--help"]):
        print("usage: compare.py <old-label> <new-label> [--csv PATH] | --validate <label> [--csv PATH]")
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
    if len(args) == 2 and args[0] == "--validate":
        picked = validate_suite(rows, args[1])
        compare_environments(csv_path, args[1], args[1])
        print(f"Validated {args[1]}: all {len(picked)} fixed-suite rows and recorded clock/environment checks")
        return 0
    if len(args) != 2:
        sys.exit("usage: compare.py <old-label> <new-label> [--csv PATH]")
    old, new = validate_suite(rows, args[0]), validate_suite(rows, args[1])
    compare_environments(csv_path, args[0], args[1])
    for field in ("gpu", "cuda_version"):
        old_values = {row[field] for row in old.values()}
        new_values = {row[field] for row in new.values()}
        if old_values != new_values:
            sys.exit(f"REFUSING TO COMPARE: {field} differs ({old_values} vs {new_values})")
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
