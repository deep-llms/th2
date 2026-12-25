"""Synthetic tasks where input-dependent depth, revisiting a module and STOP should matter (docs/DOT_SYNTH_20261124.md).

Every task has a fixed-length prompt with the answer at the end, so config.prefix = answer start and the standard
token_losses (and the DOT rollouts) score only answer tokens. Difficulty varies WITHOUT changing the sequence length or
introducing unseen tokens, so models can be tested beyond the training difficulty.

  chain : N nodes form disjoint chains (node -> next node, last node -> END), listed as shuffled (node, successor)
          pairs. QUERIES queries per sequence: a start node x, answer = the last node of x's chain, k hops away. The
          graph is always CHAINS chains of CHAIN_LEN nodes, only the query distances change (chance = 1 / CHAINS).
          The model must follow pointers until END: repeated lookups (revisiting) and a data-dependent stop.
          Train k = 1..4, test k = 1..7. (s01 used one query per sequence and random distractor chains: every model
          stayed at a chance level that rose with k.)
  opseq : apply a listed sequence of string operations, placed in random slots among M_MAX (NOP elsewhere), to an
          8-digit string; output the result. Train m = 1..3 operations, test m = 1..6. (s01 left slots 4..6 always NOP,
          which made m >= 4 a positional shift rather than a longer composition.)
"""
import numpy as np
import torch

PAD, SEP, QUERY, NOP, END = 0, 1, 2, 3, 4
NODE0, CHAINS, CHAIN_LEN, QUERIES, SYMBOLS = 16, 4, 8, 8, 48  # node ids [16, 64)
N_NODES = CHAINS * CHAIN_LEN
DIGIT0 = 64  # digits 0..9
OP0 = 80  # operation tokens
OPS = ('rev', 'rotl', 'inc', 'swap')
STR_LEN, M_MAX = 8, 6
VOCAB = 128


def chain_spec():
    length = 2 * N_NODES + 1 + 2 * QUERIES  # pairs, SEP, (start, answer) x QUERIES
    return dict(length=length, prefix=2 * N_NODES + 1)


def chain_batch(n, ks, rng):
    """n sequences, QUERIES queries each; every query's hop count is drawn from ks. The graph is always CHAINS chains
    of CHAIN_LEN nodes (random labels, shuffled pair order), so only the query distances change between train and test
    and a 'guess a chain end' strategy scores 1 / CHAINS at every distance."""
    spec = chain_spec()
    out = np.zeros((n, spec['length']), dtype=np.int64)
    ks = np.asarray(ks)
    k_all = np.zeros((n, QUERIES), dtype=np.int64)
    for r in range(n):
        labels = (NODE0 + rng.permutation(SYMBOLS)[:N_NODES]).reshape(CHAINS, CHAIN_LEN)
        succ = {int(c): (int(chain[j + 1]) if j + 1 < CHAIN_LEN else END) for chain in labels for j, c in enumerate(chain)}
        keys = rng.permutation(np.fromiter(succ.keys(), dtype=np.int64))
        out[r, :2 * N_NODES] = np.stack([keys, [succ[int(a)] for a in keys]], 1).reshape(-1)
        out[r, 2 * N_NODES] = SEP
        for q in range(QUERIES):
            k = int(rng.choice(ks))
            chain = labels[int(rng.integers(CHAINS))]
            k_all[r, q] = k
            out[r, spec['prefix'] + 2 * q:spec['prefix'] + 2 * q + 2] = (chain[CHAIN_LEN - 1 - k], chain[-1])
    return out, k_all


def chain_answers():
    """Indices of answer tokens within the scored range (positions prefix..length-1); each answer is its own unit."""
    return [[2 * q + 1] for q in range(QUERIES)]


def _apply(op, s):
    if op == 'rev':
        return s[::-1]
    if op == 'rotl':
        return s[1:] + s[:1]
    if op == 'inc':
        return [(c + 1) % 10 for c in s]
    if op == 'swap':
        t = list(s)
        for i in range(0, len(t) - 1, 2):
            t[i], t[i + 1] = t[i + 1], t[i]
        return t
    raise ValueError(op)


def opseq_spec():
    length = M_MAX + 1 + STR_LEN + 1 + STR_LEN  # ops (NOP padded), SEP, string, QUERY, answer string
    return dict(length=length, prefix=length - STR_LEN)


def opseq_batch(n, ms, rng):
    """Operations sit in random slots among M_MAX (order kept, NOP elsewhere), so every slot carries operations in
    training; only the number of operations changes at test time."""
    spec = opseq_spec()
    out = np.zeros((n, spec['length']), dtype=np.int64)
    m = rng.choice(np.asarray(ms), size=n)
    for r in range(n):
        ops = [OPS[i] for i in rng.integers(0, len(OPS), size=int(m[r]))]
        s = [int(c) for c in rng.integers(0, 10, size=STR_LEN)]
        t = s
        for op in ops:
            t = _apply(op, t)
        slots = np.sort(rng.choice(M_MAX, size=len(ops), replace=False))
        op_tokens = [NOP] * M_MAX
        for slot, o in zip(slots, ops):
            op_tokens[slot] = OP0 + OPS.index(o)
        out[r] = op_tokens + [SEP] + [DIGIT0 + c for c in s] + [QUERY] + [DIGIT0 + c for c in t]
    return out, m


def opseq_answers():
    return [list(range(STR_LEN))]  # one unit: the whole output string


TASKS = {
    'chain': dict(spec=chain_spec, batch=chain_batch, answers=chain_answers, train=(1, 2, 3, 4),
                  test=(1, 2, 3, 4, 5, 6, 7)),
    'opseq': dict(spec=opseq_spec, batch=opseq_batch, answers=opseq_answers, train=(1, 2, 3), test=(1, 2, 3, 4, 5, 6)),
}


def to_device(tokens, device):
    return torch.as_tensor(tokens, dtype=torch.long, device=device)


# ---- chain24 (council R09, 26 Dec; Codex's repaired chain): ONE query per row, so no earlier (start, answer) pair in the
# causal prefix can be copied (the s01-s11 'chain' layout with 8 queries per row lets a no-lookup rule reach 76.2%).
# 4 chains x 24 nodes = all 96 labels 16..111 (permuted per row), the 96 (node, successor) pairs shuffled, SEP, the start
# node, the answer (the start's chain end, k hops away). Chance = 1 / 4 at every k; k up to 23 without changing length.
C24_CHAINS, C24_LEN, C24_NODE0 = 4, 24, 16
C24_NODES = C24_CHAINS * C24_LEN  # 96 -> labels 16..111 < VOCAB


def chain24_spec():
    length = 2 * C24_NODES + 1 + 2  # pairs, SEP, start, answer
    return dict(length=length, prefix=length - 1)


def chain24_batch(n, ks, rng):
    """n rows; each row's hop count k is drawn from ks. Returns (tokens (n, 195) int64, k (n,) int64)."""
    spec = chain24_spec()
    out = np.zeros((n, spec['length']), dtype=np.int64)
    ks = np.asarray(ks)
    k_all = np.zeros(n, dtype=np.int64)
    for r in range(n):
        labels = (C24_NODE0 + rng.permutation(C24_NODES)).reshape(C24_CHAINS, C24_LEN)
        succ = np.full(C24_NODES + C24_NODE0, -1, dtype=np.int64)
        succ[labels[:, :-1].reshape(-1)] = labels[:, 1:].reshape(-1)
        succ[labels[:, -1]] = END
        keys = C24_NODE0 + rng.permutation(C24_NODES)
        out[r, :2 * C24_NODES] = np.stack([keys, succ[keys]], 1).reshape(-1)
        out[r, 2 * C24_NODES] = SEP
        k = int(rng.choice(ks))
        chain = labels[int(rng.integers(C24_CHAINS))]
        out[r, 2 * C24_NODES + 1] = chain[C24_LEN - 1 - k]
        out[r, 2 * C24_NODES + 2] = chain[-1]
        k_all[r] = k
    return out, k_all


def chain24q_spec(queries):
    length = 2 * C24_NODES + 1 + 2 * queries
    return dict(length=length, prefix=2 * C24_NODES + 1)


def chain24q_batch(n, ks, rng, queries=8):
    """chain24 with several (start, answer) pairs per row (council R09 v2, Codex 07): min(queries, 4 x len(ks)) distinct
    (chain, k) pairs drawn WITHOUT replacement from the 4 chains x the open levels, so no start node repeats (with only
    k = 1 open there are just 4 valid starts). Training only: every answer is scored; measurement keeps the one-query
    chain24 rows. Returns (tokens (n, 193 + 2 q), k (n, q)) with q = min(queries, 4 len(ks))."""
    levels = sorted({int(k) for k in ks})
    q = min(int(queries), C24_CHAINS * len(levels))
    out = np.zeros((n, 2 * C24_NODES + 1 + 2 * q), dtype=np.int64)
    k_all = np.zeros((n, q), dtype=np.int64)
    base = 2 * C24_NODES + 1
    combos = [(c, k) for c in range(C24_CHAINS) for k in levels]
    for r in range(n):
        labels = (C24_NODE0 + rng.permutation(C24_NODES)).reshape(C24_CHAINS, C24_LEN)
        succ = np.full(C24_NODES + C24_NODE0, -1, dtype=np.int64)
        succ[labels[:, :-1].reshape(-1)] = labels[:, 1:].reshape(-1)
        succ[labels[:, -1]] = END
        keys = C24_NODE0 + rng.permutation(C24_NODES)
        out[r, :2 * C24_NODES] = np.stack([keys, succ[keys]], 1).reshape(-1)
        out[r, 2 * C24_NODES] = SEP
        for j, ci in enumerate(rng.choice(len(combos), size=q, replace=False)):
            c, k = combos[int(ci)]
            out[r, base + 2 * j:base + 2 * j + 2] = (labels[c, C24_LEN - 1 - k], labels[c, -1])
            k_all[r, j] = k
    return out, k_all


def chainL_spec(chain_len, queries=1):
    nodes = C24_CHAINS * int(chain_len)
    return dict(length=2 * nodes + 1 + 2 * int(queries), prefix=2 * nodes + 1 + (1 if int(queries) == 1 else 0))


def chainL_batch(n, ks, rng, chain_len, queries=1):
    """chain24 / chain24q generalised to any chain length (council R09 milestone: chain8 = 4 x 8 nodes, labels 16..47).
    queries = 1: one query per row (measurement rows); queries > 1: min(queries, 4 len(ks)) distinct (chain, k) pairs."""
    L = int(chain_len)
    nodes = C24_CHAINS * L
    levels = sorted({int(k) for k in ks})
    if max(levels) > L - 1:
        raise ValueError('k must be below the chain length')
    q = 1 if int(queries) == 1 else min(int(queries), C24_CHAINS * len(levels))
    out = np.zeros((n, 2 * nodes + 1 + 2 * q), dtype=np.int64)
    k_all = np.zeros((n, q), dtype=np.int64)
    base = 2 * nodes + 1
    combos = [(c, k) for c in range(C24_CHAINS) for k in levels]
    for r in range(n):
        labels = (C24_NODE0 + rng.permutation(nodes)).reshape(C24_CHAINS, L)
        succ = np.full(nodes + C24_NODE0, -1, dtype=np.int64)
        succ[labels[:, :-1].reshape(-1)] = labels[:, 1:].reshape(-1)
        succ[labels[:, -1]] = END
        keys = C24_NODE0 + rng.permutation(nodes)
        out[r, :2 * nodes] = np.stack([keys, succ[keys]], 1).reshape(-1)
        out[r, 2 * nodes] = SEP
        if q == 1:
            picks = [(int(rng.integers(C24_CHAINS)), int(rng.choice(levels)))]
        else:
            picks = [combos[int(i)] for i in rng.choice(len(combos), size=q, replace=False)]
        for j, (c, k) in enumerate(picks):
            out[r, base + 2 * j:base + 2 * j + 2] = (labels[c, L - 1 - k], labels[c, -1])
            k_all[r, j] = k
    return out, k_all
