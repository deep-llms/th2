"""R37 (council R37): packed code / math training rows (scripts/r37_prep.py outputs: <source>_<split>.bin u4 and
.starts u1, 512 tokens per row, documents joined by EOS, no single-document check) and the per-step mix of the
continued-training phase: the last rows of each 32-row DCLM batch are replaced by rows of the given sources, in the
order given (spec r37_mix = [(source, rows per step), ...]). Each source is read through a fixed permutation seeded by
(37, seed, source) and never repeats a row within the run (checked at start)."""
from pathlib import Path

import numpy as np
import torch

ROW = 512


class PackedRows:
    def __init__(self, stem):
        if Path(str(stem) + '.bin').stat().st_size == 0:  # an empty split (smoke runs)
            self.ids, self.starts = np.zeros((0, ROW), '<u4'), np.zeros((0, ROW), 'u1')
            return
        self.ids = np.memmap(str(stem) + '.bin', mode='r', dtype='<u4').reshape(-1, ROW)
        self.starts = np.memmap(str(stem) + '.starts', mode='r', dtype='u1').reshape(-1, ROW)
        if self.ids.shape != self.starts.shape:
            raise ValueError('packed rows: .bin / .starts shape mismatch')

    def __len__(self):
        return len(self.ids)

    def batch(self, ix, device):
        return torch.as_tensor(np.array(self.ids[np.asarray(ix)], dtype=np.int64), device=device)


class PackedMix:
    def __init__(self, root, mix, seed, steps):
        self.parts = []
        for name, n in mix:
            rows = PackedRows(Path(root)/f'{name}_train')
            need = int(n) * int(steps)
            if need > len(rows):
                raise ValueError(f'r37 mix: {name} has {len(rows)} rows, {need} needed (no repeats)')
            perm = np.random.default_rng((37, int(seed), sum(map(ord, name)))).permutation(len(rows))[:need]
            self.parts.append((name, int(n), rows, perm))
        self.n = sum(n for _, n, _, _ in self.parts)

    def batch(self, step, device):
        out = [rows.batch(perm[step * n:(step + 1) * n], device) for _, n, rows, perm in self.parts]
        return torch.cat(out, 0)
