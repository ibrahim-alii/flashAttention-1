import copy
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from compare import ENVIRONMENT_FIELDS, KEY_FIELDS, SUITE, compare_environments, load_gpu_samples, validate_suite


class BenchmarkContract(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for kernel in ("naive", "flash_v1", "flash_v2"):
            for case in SUITE:
                row = dict(zip(KEY_FIELDS, (kernel, *(str(int(v)) for v in case[:5]), "fp32")))
                row.update(label="test", warmup_iters=str(case[5]), benchmark_iters=str(case[6]),
                           min_ms="1", median_ms="2", p90_ms="3", gpu="test-gpu",
                           cuda_version="13.3", git_commit="test-commit")
                self.rows.append(row)

    def test_complete_suite(self):
        self.assertEqual(len(validate_suite(self.rows, "test")), 21)

    def test_tensor_math_cannot_be_labeled_scalar_fp32(self):
        for row in self.rows:
            if row['kernel'] == 'flash_v2':
                row['dtype'] = 'fp32_tf32x3_qk'
        with self.assertRaises(SystemExit):
            validate_suite(self.rows, 'test')

    def test_matching_headlines_and_causal_guard(self):
        for causal in (False, True):
            self.assertIn((4, 8, 512, 64, causal, 30, 100), SUITE)
        self.assertIn((4, 8, 2048, 64, True, 10, 20), SUITE)

    def test_sampler_may_stop_during_its_final_row(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "gpu-samples.csv"
            header = "clocks.current.sm [MHz],clocks.current.memory [MHz],utilization.gpu [%]\n"
            complete = "900 MHz,7001 MHz,100 %\n"
            path.write_text(header + complete + "900 MHz,7001 MHz")
            self.assertEqual(len(load_gpu_samples(path)), 1)
            path.write_text(header + "900 MHz,7001 MHz\n" + complete)
            with self.assertRaises(SystemExit):
                load_gpu_samples(path)

    def test_recorder_uses_heading_compact_table_and_picture(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            csv_path = root / "bench.csv"
            rows = [{**row, "checksum": "1"} for row in self.rows]
            with csv_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            picture = root / "nsight proof.svg"
            picture.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
            log = root / "results.md"
            command = [sys.executable, str(Path(__file__).with_name("record_optimization.py")),
                       "--label", "test", "--summary", "constant array indexing",
                       "--why", "measured result", "--picture", str(picture),
                       "--csv", str(csv_path), "--log", str(log)]
            subprocess.run(command, check=True, capture_output=True)
            text = log.read_text(encoding="utf-8")
            self.assertIn("## constant array indexing", text)
            self.assertNotIn("## test", text)
            self.assertEqual(text.count("| n="), 7)
            self.assertIn("![profile evidence](<nsight proof.svg>)", text)
            picture.unlink()
            result = subprocess.run(command, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(log.read_text(encoding="utf-8"), text)

    def test_missing_or_duplicate_case(self):
        legacy = [r for r in self.rows if (r["N"], r["causal"]) != ("512", "1")]
        for rows in (self.rows[:-1], self.rows + [self.rows[0]], legacy):
            with self.subTest(count=len(rows)), self.assertRaises(SystemExit):
                validate_suite(rows, "test")

    def test_changed_protocol_or_invalid_measurement(self):
        for field, value in (("warmup_iters", "0"), ("benchmark_iters", "1"),
                             ("gpu", "different"), ("cuda_version", "different"),
                             ("git_commit", "different"), ("median_ms", "nan"),
                             ("min_ms", "0"), ("p90_ms", "1")):
            rows = copy.deepcopy(self.rows)
            rows[0][field] = value
            with self.subTest(field=field), self.assertRaises(SystemExit):
                validate_suite(rows, "test")

    def test_environment_must_match_and_be_locked(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original = {field: "test" for field in ENVIRONMENT_FIELDS}
            original.update(clock_lock_accepted=True, sm_clock_mhz=900, gpu_identity="gpu")
            for label in ("before", "after"):
                (root / label).mkdir()
                (root / label / "environment.json").write_text(
                    json.dumps(original)
                )
                (root / label / "gpu-samples.csv").write_text(
                    "clocks.current.sm [MHz], clocks.current.memory [MHz], utilization.gpu [%]\n"
                    "900 MHz, 7001 MHz, 100 %\n"
                )
            compare_environments(root / "bench.csv", "before", "after")
            for update in ({"sm_clock_mhz": 1680}, {"gpu_identity": "other"}, {"clock_lock_accepted": False}):
                environment = {**original, **update}
                (root / "after" / "environment.json").write_text(json.dumps(environment))
                with self.subTest(update=update), self.assertRaises(SystemExit):
                    compare_environments(root / "bench.csv", "before", "after")
            (root / "after" / "environment.json").write_text(json.dumps(original))
            for sample in ("800 MHz, 7001 MHz, 100 %", "900 MHz, 810 MHz, 100 %"):
                (root / "after" / "gpu-samples.csv").write_text(
                    "clocks.current.sm [MHz], clocks.current.memory [MHz], utilization.gpu [%]\n" + sample + "\n"
                )
                with self.subTest(sample=sample), self.assertRaises(SystemExit):
                    compare_environments(root / "bench.csv", "before", "after")


if __name__ == "__main__":
    unittest.main()
