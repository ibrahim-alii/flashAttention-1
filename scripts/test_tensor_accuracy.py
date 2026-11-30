#!/usr/bin/env python3
"""check tensor qk against fp64 on cancellation and exponent edge cases."""

import argparse
import math
import subprocess
import tempfile
from pathlib import Path

import torch

from verify_pytorch import read_output, write_tensor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    args = parser.parse_args()
    for d in (32, 64, 128):
        for causal in (False, True):
            for kind in ('cancellation', 'subnormal', 'small_residual', 'large'):
                shape = (1, 2, 33, d)
                q, k = torch.zeros(shape), torch.zeros(shape)
                torch.manual_seed(d)
                v = torch.randn(shape)
                if kind == 'cancellation':
                    q[..., 0], q[..., 1] = 1.00017, 1.00013
                    k[..., ::2, 0], k[..., ::2, 1] = 1000.0, -1000.0
                elif kind == 'subnormal':
                    q[..., 0] = 1e-39
                    k[..., ::2, 0] = 1e38
                elif kind == 'small_residual':
                    q[..., 0] = math.ldexp(1.00013, -125)
                    k[..., ::2, 0] = 2e38
                else:
                    q[..., 0] = torch.finfo(torch.float32).max
                    k[..., ::2, 0] = 1e-38
                scores = q.double() @ k.double().transpose(-1, -2) / math.sqrt(d)
                if causal:
                    scores.masked_fill_(torch.ones(33, 33, dtype=torch.bool).triu(1), -math.inf)
                reference = (torch.softmax(scores, dim=-1) @ v.double()).float()
                with tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    for name, tensor in zip(('Q', 'K', 'V'), (q, k, v)):
                        write_tensor(root / f'{name}.bin', tensor)
                    command = [str(args.binary.resolve()), '--variant', 'flash_v2', '--B', '1',
                               '--H', '2', '--N', '33', '--d', str(d), '--run-only',
                               '--input-dir', str(root), '--output', str(root / 'O.bin')]
                    if causal:
                        command.append('--causal')
                    subprocess.run(command, check=True)
                    output = read_output(root / 'O.bin', shape)
                torch.testing.assert_close(output, reference, atol=1e-4, rtol=1e-3)
                if kind != 'cancellation':
                    torch.testing.assert_close(output, reference, atol=1e-5, rtol=0)
                print(f'{kind} d={d} causal={causal} max_abs={(output-reference).abs().max().item():.3e} pass', flush=True)


if __name__ == '__main__':
    main()
