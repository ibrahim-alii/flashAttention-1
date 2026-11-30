import argparse
import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from bench_library import check_native_row, reset_clocks, run, summarize, time_library
from verify_pytorch import write_tensor


BINARY = None


class LibraryContract(unittest.TestCase):
    def test_timed_inputs_must_match_the_validated_output(self):
        row = dict(checksum='148240', median_ms='1', min_ms='.9', p90_ms='1.1')
        self.assertEqual(check_native_row(row, 148240)['median_ms'], 1)
        with self.assertRaisesRegex(RuntimeError, 'did not use the validated inputs'):
            check_native_row(row, 0)

    def test_reset_attempts_both_clocks_after_failure(self):
        with patch('bench_library.subprocess.run') as command:
            command.return_value = subprocess.CompletedProcess([], 1, '', 'denied')
            with self.assertRaisesRegex(RuntimeError, 'clock reset failed'):
                reset_clocks()
            self.assertEqual(command.call_count, 2)
            self.assertIn('--reset-gpu-clocks', command.call_args_list[0].args[0])
            self.assertIn('--reset-memory-clocks', command.call_args_list[1].args[0])

    def test_statistics_match_native_convention(self):
        self.assertEqual(summarize([10, 1, 9, 2, 8, 3, 7, 4, 6, 5]),
                         dict(min_ms=1, median_ms=5.5, p90_ms=9))
        for invalid in ([], [0], [float('nan')]):
            with self.assertRaises(ValueError):
                summarize(invalid)

    def test_battery_blocks_timing_before_creating_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            binary = Path(temporary) / 'native.exe'
            binary.touch()
            args = argparse.Namespace(binary=binary, output=Path(temporary) / 'results', check_only=False)
            with patch('bench_library.require_ac_power', side_effect=RuntimeError('battery')):
                with self.assertRaisesRegex(RuntimeError, 'battery'):
                    run(args)
            self.assertFalse(args.output.exists())

    def test_timing_forces_backend_and_counts_launches(self):
        with patch('bench_library.sdpa_kernel') as backend, \
             patch('bench_library.functional.scaled_dot_product_attention') as attention, \
             patch('bench_library.torch.cuda.Event') as event, \
             patch('bench_library.torch.cuda.synchronize') as synchronize:
            event.return_value.elapsed_time.return_value = 2.0
            measured = time_library(None, None, None, True, 3, 5)
            backend.assert_called_once()
            self.assertEqual(backend.call_args.args[0].name, 'EFFICIENT_ATTENTION')
            self.assertEqual(attention.call_count, 8)
            self.assertEqual(synchronize.call_count, 3)
            self.assertEqual(measured['samples_ms'], [2.0] * 5)

    def test_unsupported_backend_does_not_fall_back(self):
        with patch('bench_library.sdpa_kernel', side_effect=RuntimeError('unsupported backend')), \
             patch('bench_library.functional.scaled_dot_product_attention') as attention:
            with self.assertRaisesRegex(RuntimeError, 'unsupported backend'):
                time_library(None, None, None, False, 1, 1)
            attention.assert_not_called()

    def test_native_benchmark_uses_supplied_inputs(self):
        if BINARY is None:
            self.skipTest('pass --binary for the native input test')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            tensor = torch.zeros((1, 1, 17, 32))
            for name in ('Q', 'K'):
                write_tensor(root / f'{name}.bin', tensor)
            command = [str(BINARY), '--variant', 'flash_v2', '--B', '1', '--H', '1',
                       '--N', '17', '--d', '32', '--no-check', '--warmup', '0', '--iters', '1',
                       '--input-dir', str(root)]
            for value in (0.0, 1.0):
                write_tensor(root / 'V.bin', tensor + value)
                output = root / f'{int(value)}.csv'
                subprocess.run(command + ['--csv', str(output)], check=True, capture_output=True)
                with output.open(newline='') as handle:
                    row, = list(csv.DictReader(handle))
                self.assertEqual(float(row['checksum']), value * sum(range(1, 17*32 + 1)))
            with (root / 'V.bin').open('ab') as handle:
                handle.write(b'extra')
            failed = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn('could not read benchmark', failed.stderr)
            failed = subprocess.run(command + ['--suite'], capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn('--input-dir requires a single shape', failed.stderr)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--binary', type=Path)
    args, remaining = parser.parse_known_args()
    BINARY = args.binary.resolve() if args.binary else None
    unittest.main(argv=[sys.argv[0], *remaining])
