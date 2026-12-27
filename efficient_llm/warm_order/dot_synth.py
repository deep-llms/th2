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


# carry16 (council R20, 26 Dec; Codex 01 / 04 section 1 + Gemini 05 section 1): column-wise addition with a controlled
# carry-dependency length. 16 columns j = 0 (units) .. 15, each a triple (name P_j, a_j, b_j); the 16 triples are SHUFFLED
# in the prompt (no positional shortcut), then SEP, then query pairs (P_q, y_q) with y_q = (a_q + b_q + carry_q) mod 10.
# carry_q comes from the nearest lower column j* < q whose digit sum is not 9 (1 if that sum >= 10); k(q) = q - j* is the
# dependency length (k = 1: the column right below decides; k = 5: four propagating columns of sum 9 in between).
CARRY_COLS, CARRY_DIGIT0, CARRY_NAME0 = 16, 16, 32  # digits 0..9 -> tokens 16..25, names P0..P15 -> 32..47 (< VOCAB)


CARRY_LABEL0, CARRY_LABELS = 48, 64  # carry16_linked (Gemini R22): per-row random column labels from tokens 48..111


def carry_width(linked=False):
    return 4 if linked else 3


def carry_spec(queries=1, linked=False):
    q, w = int(queries), carry_width(linked)
    return dict(length=w * CARRY_COLS + 1 + 2 * q, prefix=w * CARRY_COLS + 1 + (1 if q == 1 else 0))


def _carry_k(d):
    """d (16,) column sums -> k (16,) dependency length into each column and carry (16,) into each column."""
    k = np.zeros(CARRY_COLS, dtype=np.int64)
    c = np.zeros(CARRY_COLS, dtype=np.int64)
    for q in range(CARRY_COLS):
        j = q - 1
        while j >= 0 and d[j] == 9:
            j -= 1
        k[q] = q - j  # j = -1: no generating column below, carry 0
        c[q] = int(j >= 0 and d[j] >= 10)
    return k, c


def _pair_with_sum(rng, s):
    lo, hi = max(0, s - 9), min(9, s)
    a = int(rng.integers(lo, hi + 1))
    return a, s - a


def _carry_row(perm, a, b, labels=None):
    """labels None: fixed names P_j (carry16); labels (16,): per-row random labels, each column written as the linked
    quadruple (L_j, L_{j-1}, a_j, b_j) with L_{-1} = END (carry16_linked: one lookup per step down the columns)."""
    if labels is None:
        row = np.zeros(3 * CARRY_COLS, dtype=np.int64)
        for slot, j in enumerate(perm):
            row[3 * slot:3 * slot + 3] = (CARRY_NAME0 + j, CARRY_DIGIT0 + a[j], CARRY_DIGIT0 + b[j])
        return row
    row = np.zeros(4 * CARRY_COLS, dtype=np.int64)
    for slot, j in enumerate(perm):
        row[4 * slot:4 * slot + 4] = (labels[j], labels[j - 1] if j > 0 else END, CARRY_DIGIT0 + a[j], CARRY_DIGIT0 + b[j])
    return row


def _carry_labels(rng, linked):
    return (CARRY_LABEL0 + rng.choice(CARRY_LABELS, CARRY_COLS, replace=False)) if linked else None


def _carry_name(j, labels):
    return CARRY_NAME0 + j if labels is None else labels[j]


def carry_batch(n, ks, rng, queries=8, p9=.5, return_k=False, linked=False):
    """Training rows: column sums are 9 with probability p9 (otherwise uniform over the other sums), then up to `queries`
    distinct query columns whose dependency length is in ks (k levels balanced). Returns tokens (n, 49 + 2q) int64."""
    q = int(queries)
    levels = sorted({int(x) for x in ks})
    spec = carry_spec(q, linked)
    W = carry_width(linked) * CARRY_COLS
    out = np.zeros((n, spec['length']), dtype=np.int64)
    kq = np.zeros((n, q), dtype=np.int64)
    sums_not9 = [s for s in range(19) if s != 9]
    r = 0
    while r < n:
        d = np.where(rng.random(CARRY_COLS) < p9, 9, rng.choice(sums_not9, CARRY_COLS))
        a, b = np.zeros(CARRY_COLS, dtype=np.int64), np.zeros(CARRY_COLS, dtype=np.int64)
        for j in range(CARRY_COLS):
            a[j], b[j] = _pair_with_sum(rng, int(d[j]))
        k, c = _carry_k(d)
        pool = {lv: [j for j in range(CARRY_COLS) if k[j] == lv] for lv in levels}
        picks = []
        while len(picks) < q:
            avail = [lv for lv in levels if pool[lv]]
            if not avail:
                break
            lv = avail[int(rng.integers(len(avail)))]
            picks.append(pool[lv].pop(int(rng.integers(len(pool[lv])))))
        if len(picks) < q:
            continue  # resample the row (rare with p9 = 0.5)
        perm = rng.permutation(CARRY_COLS)
        labels = _carry_labels(rng, linked)
        out[r, :W] = _carry_row(perm, a, b, labels)
        out[r, W] = SEP
        for i, j in enumerate(picks):
            out[r, W + 1 + 2 * i] = _carry_name(j, labels)
            out[r, W + 2 + 2 * i] = CARRY_DIGIT0 + (a[j] + b[j] + c[j]) % 10
            kq[r, i] = k[j]
        r += 1
    return (out, kq) if return_k else out


def carry_quads(n, k, rng, linked=False):
    """Test quads for dependency length k (one query per row, 4n rows in the order G, K, G2, K2 per quad):
    G / K differ only in one digit of column j = q - k (sum >= 10 vs <= 8), columns j+1..q-1 sum to 9, so the answer flips
    with the carry (counterfactual pair); for k >= 2, G2 / K2 are the same pair with one middle column changed from 9 to
    8 or 10 (one digit), so toggling column j must NOT change the answer (dependency control). Returns (tokens, has_ctrl)."""
    spec = carry_spec(1, linked)
    W = carry_width(linked) * CARRY_COLS
    out = np.zeros((4 * n, spec['length']), dtype=np.int64)
    for i in range(n):
        # carry28_linked (council R27): with 28 columns, keep the source j = q - k and the query q at least 5 columns from
        # both chain ends (k 9-12: q in 17..22 for every k, Codex R27); with 16 columns the original draw is unchanged
        margin = 5 if CARRY_COLS >= 28 else 0
        lo = max(k + margin, 17 if (margin and k >= 9) else 0)
        qcol = int(rng.integers(lo, CARRY_COLS - margin))
        j = qcol - k
        a, b = rng.integers(0, 10, CARRY_COLS), rng.integers(0, 10, CARRY_COLS)
        for m in range(j + 1, qcol):
            a[m], b[m] = _pair_with_sum(rng, 9)
        bj = int(rng.integers(2, 9))  # b_j in 2..8: a_j <= 8 - b_j (sum <= 8) and a'_j >= 10 - b_j (sum >= 10)
        b[j] = bj
        a_kill, a_gen = int(rng.integers(0, 9 - bj)), int(rng.integers(10 - bj, 10))
        perm = rng.permutation(CARRY_COLS)
        labels = _carry_labels(rng, linked)
        variants = []
        for gen in (1, 0):
            aa = a.copy(); aa[j] = a_gen if gen else a_kill
            variants.append((aa, b.copy()))
        if k >= 2:
            m = int(rng.integers(j + 1, qcol))
            up = bool(rng.integers(2))  # sum 9 -> 10 (carry 1 from m) or -> 8 (carry 0 from m), one digit; one choice per quad
            for gen in (1, 0):
                aa, bb = variants[1 - gen][0].copy(), b.copy()
                if up and aa[m] < 9:
                    aa[m] += 1
                elif up:
                    bb[m] += 1
                elif aa[m] > 0:
                    aa[m] -= 1
                else:
                    bb[m] -= 1
                variants.append((aa, bb))
        else:
            variants += variants[:2]
        for v, (aa, bb) in enumerate(variants):
            dd = aa + bb
            _, c = _carry_k(dd)
            row = out[4 * i + v]
            row[:W] = _carry_row(perm, aa, bb, labels)
            row[W] = SEP
            row[W + 1] = _carry_name(qcol, labels)
            row[W + 2] = CARRY_DIGIT0 + (aa[qcol] + bb[qcol] + c[qcol]) % 10
    return out, k >= 2
