"""Per-loop orthogonal transforms of the shared core weights (user, 4 Dec 2026: direction 1, "transform the core at every
loop with pure math"; rotations of the FFN neuron basis and of the attention query / key basis).

Loop r of core layer j uses, for a target weight W whose rows live in the rotated basis,
    FFN:   W_fc' = Q W_fc,  W_proj' = W_proj Q^T          (y = W_proj Q^T relu2(Q W_fc x); a permutation would be a no-op)
    q / k: W_q' = blockdiag_h(R_h) W_q (and W_k' likewise for 'qk'), one R_h per head, applied before RoPE.
Loop 0 is the identity, so r = 1 evaluation is the untouched model. The same (loop, layer) always uses the same Q
("rotate by depth"). Fixed kinds cycle through `cycle` distinct transforms (loop r >= 1 uses index ((r - 1) % cycle) + 1);
'hdpow' uses Q_r = Q_1^r (one fixed step per loop, extrapolates to any depth); 'givens' is learned (angles start at 0).

Kinds (n = the rotated dimension; every transform is orthogonal):
  sign    random +-1 per coordinate (mirror neurons; for ReLU^2, relu2(-z) != -relu2(z))
  blk64   random permutation, then independent Haar rotations of blocks of 64
  part25  a fixed 25% subset of coordinates per layer (same subset at every loop), Haar-rotated; the rest untouched
  hd      randomized Hadamard: random permutation, random signs, then a normalised Sylvester Hadamard on blocks of up to
          1024 coordinates (every new coordinate is an equal-magnitude +-mix of a whole block; SORF / QuaRot style)
  hdpow   Q_r = (hd_1)^r
  haar    a dense Haar-random rotation of all n coordinates
  givens  learned: a fixed random pairing of coordinates per layer, one learned angle per pair, per loop and layer
Fixed transforms are drawn on the CPU from a seed of (kind, layer, loop index, head), so CPU and GPU models agree exactly.
"""
import math

import torch

KINDS = ('sign', 'blk64', 'part25', 'hd', 'hdpow', 'haar', 'givens')
WHERE = ('ffn', 'q', 'qk')
_KIND_CODE = {k: i for i, k in enumerate(KINDS)}


def _gen(kind, layer, t, head, base):
    seed = (base + 1_000_003 * (layer + 1) + 7_919 * t + 104_729 * (head + 1) + 17 * _KIND_CODE[kind]) % (2 ** 63 - 1)
    return torch.Generator().manual_seed(seed)


def haar(n, g):
    """A Haar-random orthogonal n x n matrix (QR of a Gaussian, signs fixed by diag(R))."""
    a = torch.randn(n, n, generator=g, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    return (q * torch.sign(torch.diagonal(r)).unsqueeze(0)).float()


def hadamard(b):
    if b & (b - 1):
        raise ValueError('Sylvester Hadamard needs a power of two')
    h = torch.ones(1, 1)
    while h.shape[0] < b:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(b)


def hd_block(n, cap=1024):
    b = n & -n  # largest power of two dividing n
    return min(b, cap)


def fixed_transform(kind, n, layer, t, head=0, base=0):
    """The structured description of Q for loop index t >= 1: a dict of tensors (CPU) consumed by apply_rows."""
    g = _gen(kind, layer, t, head, base)
    if kind == 'sign':
        return dict(signs=(torch.randint(0, 2, (n,), generator=g) * 2 - 1).float())
    if kind == 'blk64':
        if n % 64:
            raise ValueError('blk64 needs n % 64 == 0')
        perm = torch.randperm(n, generator=g)
        return dict(perm=perm, blocks=torch.stack([haar(64, g) for _ in range(n // 64)]))
    if kind == 'part25':
        sub = torch.randperm(n, generator=_gen(kind, layer, 0, head, base))[: n // 4].sort().values  # same subset every loop
        return dict(subset=sub, sub_q=haar(len(sub), g))
    if kind in ('hd', 'hdpow'):
        b = hd_block(n)
        return dict(perm=torch.randperm(n, generator=g), signs=(torch.randint(0, 2, (n,), generator=g) * 2 - 1).float(),
                    shared_block=hadamard(b))
    if kind == 'haar':
        return dict(dense=haar(n, g))
    raise ValueError(kind)


def apply_rows(spec, m):
    """Q @ m for the structured Q in `spec` (m: [n, k], rows in the rotated basis). Differentiable in m."""
    if 'dense' in spec:
        return spec['dense'] @ m
    if 'subset' in spec:
        s = spec['subset']  # under autocast the product is bf16: cast back so index_copy sees one dtype
        return m.index_copy(0, s, (spec['sub_q'] @ m.index_select(0, s)).to(m.dtype))
    out = m
    if 'perm' in spec:
        out = out.index_select(0, spec['perm'])
    if 'signs' in spec:
        out = out * spec['signs'].unsqueeze(1)
    if 'blocks' in spec:
        bl = spec['blocks']
        nb, b = bl.shape[0], bl.shape[1]
        out = torch.bmm(bl, out.reshape(nb, b, -1)).reshape(m.shape)
    if 'shared_block' in spec:
        h = spec['shared_block']
        b = h.shape[0]
        out = torch.matmul(h, out.reshape(-1, b, m.shape[1])).reshape(m.shape)
    return out.to(m.dtype)


def apply_givens(m, pairs, theta):
    """Rows (p1[i], p2[i]) of m rotated by theta[i]: [a; b] -> [c a - s b; s a + c b]. Differentiable in m and theta."""
    p1, p2 = pairs
    c, s = torch.cos(theta).unsqueeze(1).to(m.dtype), torch.sin(theta).unsqueeze(1).to(m.dtype)
    a, b = m.index_select(0, p1), m.index_select(0, p2)
    return m.index_copy(0, p1, c * a - s * b).index_copy(0, p2, s * a + c * b)


class LoopRotation(torch.nn.Module):
    """Per-(loop, core layer) orthogonal transforms of the core weights; `overrides(block, r, j)` returns the parameter
    overrides for torch.func.functional_call. Learned angles (kind 'givens') are a 3-D parameter, so the authors' Muon
    grouping sends them to AdamW."""

    def __init__(self, cfg, n_core, rot):
        super().__init__()
        self.kind, self.where = rot['kind'], tuple(rot['where'])
        self.cycle, self.base = int(rot.get('cycle', 8)), int(rot.get('seed', 0))
        if self.kind not in KINDS or not self.where or set(self.where) - set(WHERE):
            raise ValueError(f'rot: kind in {KINDS}, where a non-empty subset of {WHERE}')
        if 'q' in self.where and 'qk' in self.where:
            raise ValueError("choose 'q' or 'qk'")
        if cfg.mlp_class_name != 'BaseMLP' and 'ffn' in self.where:
            raise ValueError('the FFN rotation is defined for the ungated MLP (one hidden basis)')
        if ('q' in self.where or 'qk' in self.where) and cfg.num_key_value_heads != cfg.num_attention_heads:
            raise ValueError('the query / key rotation is defined for MHA (one key head per query head)')
        self.n_ffn, self.n_head, self.head_dim = cfg.intermediate_size, cfg.num_attention_heads, cfg.n_embd // cfg.num_attention_heads
        self.n_core = n_core
        self._cache = {}
        if self.kind == 'givens':
            if self.where != ('ffn',):
                raise ValueError('learned givens angles are defined for the FFN')
            n = self.n_ffn
            self.angles = torch.nn.Parameter(torch.zeros(self.cycle, n_core, n // 2))
            for j in range(n_core):
                perm = torch.randperm(n, generator=_gen('givens', j, 0, 0, self.base))
                self.register_buffer(f'pairs_{j}', torch.stack([perm[: n // 2], perm[n // 2:]]), persistent=False)

    def index(self, r):
        return ((r - 1) % self.cycle) + 1  # r >= 1

    def _spec(self, part, n, j, t, head, device):
        key = (part, j, t, head, str(device))
        if key not in self._cache:
            # The first use can happen inside torch.inference_mode (the trainer scores calibration rows at step 0 before
            # training); tensors made there cannot be saved for backward later, so build the cache in normal mode.
            with torch.inference_mode(False):
                sp = fixed_transform('hd' if self.kind == 'hdpow' else self.kind, n, j, 1 if self.kind == 'hdpow' else t,
                                     head, self.base + (0 if part == 'ffn' else 500_009))
                self._cache[key] = {k: v.to(device) for k, v in sp.items()}
        return self._cache[key]

    def _rows(self, part, m, n, j, r, head=0):
        if self.kind == 'givens':
            pairs = getattr(self, f'pairs_{j}')
            return apply_givens(m, (pairs[0], pairs[1]), self.angles[min(r, self.cycle) - 1, j])
        if self.kind == 'hdpow':
            sp = self._spec(part, n, j, 1, head, m.device)
            for _ in range(r):
                m = apply_rows(sp, m)
            return m
        return apply_rows(self._spec(part, n, j, self.index(r), head, m.device), m)

    def _heads(self, w, j, r):
        hd = self.head_dim
        return torch.cat([self._rows('attn', w[h * hd:(h + 1) * hd], hd, j, r, head=h) for h in range(self.n_head)], 0)

    def overrides(self, block, r, j):
        if r == 0:
            return {}
        o = {}
        if 'ffn' in self.where:
            o['mlp.fc.weight'] = self._rows('ffn', block.mlp.fc.weight, self.n_ffn, j, r)
            o['mlp.proj.weight'] = self._rows('ffn', block.mlp.proj.weight.t(), self.n_ffn, j, r).t()
        if 'q' in self.where or 'qk' in self.where:
            o['attn.c_q.weight'] = self._heads(block.attn.c_q.weight, j, r)
        if 'qk' in self.where:
            o['attn.c_k.weight'] = self._heads(block.attn.c_k.weight, j, r)
        return o
