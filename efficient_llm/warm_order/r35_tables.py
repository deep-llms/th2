"""R35 (council R35, temp/council/R35/08_claude_final.md): multi-step lookup tables written in the LM's own tokens,
mixed into a short continued-training phase so that extra loops have something to compute.

A table starts with 'Table:\\n' and lists shuffled lines over random single-token names:
    arrow line  ' a -> b\\n'   (4 tokens)        value line  ' a = 7\\n'   (4 tokens)
A chain of length L is n_0 -> n_1 -> ... -> n_{L-1} = d (L lines); a query from n_{L-k} needs k lookups (k = 1: the
value line). Queries follow the table as ' Q n : d\\n' (5 tokens); the digit is predicted at the ' :' token. Every
chain's target digit is distinct within a table, and every chain is at least 2 long in the test tables, so each
target's key also appears on the right of another line (no "lone digit" shortcut, Codex R35/06).
Rows are filled with whole tables, then unqueried filler arrow lines over fresh names, cut at 512 tokens; the token
sequence is the tokenizer's own encoding of its text (checked in tests/test_r35_tables.py).

Training (kind 'M' / 'S'): 5 chains of length 8 (40 lines) per table, 3 queries on 3 different chains; 'M' asks at
k ~ U{1..8}, 'S' at k = 1 (the same tables and answers; only the start node differs).
Test quads: 40 lines = chains (16, 16, 3, 3, 2); for one k, four rows: query the node at distance k on long chain A,
then on long chain B, on the table and on its edge-swapped copy (the lines of the two nodes at distance
m = ceil(k / 2) from their targets exchange their right-hand sides, so the answers of A and B exchange). The line
order is the same in both copies. A quad is solved when all four answers are right (top-1 over the vocabulary).
fmt 'natural' (T2) writes the same graph as ' a points to b.\\n' / ' a is 7.\\n'.
"""
import os
import re
from functools import lru_cache

import numpy as np

TOKENIZER = os.environ.get('DOT_TOKENIZER', '/disk/thuat/dot_data_20261126/tokenizer/tokenizer.json')
ROW = 512
STOP = {'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'any', 'can', 'had', 'her', 'was', 'one', 'our', 'out',
        'day', 'get', 'has', 'him', 'his', 'how', 'man', 'new', 'now', 'old', 'see', 'two', 'way', 'who', 'boy', 'did',
        'its', 'let', 'put', 'say', 'she', 'too', 'use', 'is', 'to', 'of', 'in', 'it', 'on', 'be', 'as', 'at', 'by',
        'or', 'an', 'we', 'he', 'do', 'if', 'me', 'my', 'no', 'so', 'up', 'us', 'go', 'am'}


@lru_cache(maxsize=4)
def vocab(path=None):
    """Single-token names (' ' + 2-3 lowercase letters that encode back to that one token, minus a short stop list) and
    the fixed format tokens, from the real tokenizer."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path or TOKENIZER))
    names = []
    for t, i in tok.get_vocab().items():
        if re.fullmatch('Ġ[a-z]{2,3}', t) and t[1:] not in STOP and tok.encode(' ' + t[1:]).ids == [i]:
            names.append(i)

    def one(s):
        ids = tok.encode(s).ids
        if len(ids) != 1:
            raise ValueError(f'{s!r} is not one token: {ids}')
        return ids[0]
    return dict(names=np.array(sorted(names), dtype=np.int64), digits=np.array([one(f' {d}') for d in range(10)]),
                header=list(tok.encode('Table:\n').ids), arrow=one(' ->'), eq=one(' ='), q=one(' Q'), colon=one(' :'),
                nl=one('\n'), points=one(' points'), to=one(' to'), dot=one('.'), is_=one(' is'))


def filler(rng, voc, toks, n=ROW):
    """Fill to n tokens with unqueried arrow lines over fresh random names, then cut at n."""
    toks = list(toks)
    while len(toks) < n:
        a, b = rng.choice(voc['names'], size=2, replace=False)
        toks += [int(a), voc['arrow'], int(b), voc['nl']]
    return toks[:n]


def make_table(rng, lengths, voc):
    """Chains of the given lengths over distinct names, distinct target digits, and a random line order.
    Returns dict(chains=[node arrays], digits=[digit index per chain], lines=[(key, kind, rhs)] in shown order)."""
    names = rng.choice(voc['names'], size=sum(lengths), replace=False)
    if len(lengths) > 10:
        raise ValueError('at most 10 chains (distinct digits)')
    digits = rng.choice(10, size=len(lengths), replace=False)
    chains, at, lines = [], 0, []
    for c, L in enumerate(lengths):
        nodes = names[at:at + L]
        at += L
        chains.append(nodes)
        for j in range(L - 1):
            lines.append((int(nodes[j]), 'arrow', int(nodes[j + 1])))
        lines.append((int(nodes[-1]), 'value', int(voc['digits'][digits[c]])))
    order = rng.permutation(len(lines))
    return dict(chains=chains, digits=[int(d) for d in digits], lines=[lines[i] for i in order])


def table_tokens(table, voc, queries, fmt='arrow'):
    """Tokens of a table and its queries [(chain, k)]; returns (tokens, [(position of ' :', digit token)])."""
    toks = list(voc['header'])
    for key, kind, rhs in table['lines']:
        if fmt == 'arrow':
            toks += [key, voc['arrow'] if kind == 'arrow' else voc['eq'], rhs, voc['nl']]
        else:
            toks += ([key, voc['points'], voc['to'], rhs, voc['dot'], voc['nl']] if kind == 'arrow'
                     else [key, voc['is_'], rhs, voc['dot'], voc['nl']])
    out = []
    for c, k in queries:
        nodes = table['chains'][c]
        toks += [voc['q'], int(nodes[len(nodes) - int(k)]), voc['colon']]
        out.append((len(toks) - 1, answer(table, c, k)))
        toks += [out[-1][1], voc['nl']]
    return toks, out


def answer(table, c, k):
    """Follow the shown lines from the node at distance k on chain c (handles edge-swapped tables)."""
    rhs = {key: (kind, r) for key, kind, r in table['lines']}
    node = int(table['chains'][c][len(table['chains'][c]) - int(k)])
    for _ in range(64):
        kind, r = rhs[node]
        if kind == 'value':
            return r
        node = r
    raise ValueError('cycle')


def train_row(rng, kind, voc, chain_len=8, n_chains=5, n_queries=3):
    row = []
    while True:
        t = make_table(rng, [chain_len] * n_chains, voc)
        cs = rng.choice(n_chains, size=n_queries, replace=False)
        ks = rng.integers(1, chain_len + 1, size=n_queries)  # drawn for both kinds: M and S keep one random stream
        if kind == 'S':  # (same tables, chains and answers; only the start node differs)
            ks = np.ones(n_queries, dtype=np.int64)
        toks, _ = table_tokens(t, voc, list(zip(cs.tolist(), ks.tolist())))
        if len(row) + len(toks) > ROW:
            break
        row += toks
    return np.array(filler(rng, voc, row), dtype=np.int64)


def train_rows(seed, step, n, kind, voc=None):
    """n training rows for one step, a pure function of (seed, step, kind's draws)."""
    voc = voc or vocab()
    rng = np.random.default_rng((35, int(seed), int(step)))
    return np.stack([train_row(rng, kind, voc) for _ in range(n)])


def swap_edges(table, a, b, m):
    """A copy of the table where the lines of the nodes at distance m from the targets of chains a and b exchange their
    right-hand sides (m = 1: the two value lines exchange digits); the line order is unchanged."""
    ka = int(table['chains'][a][len(table['chains'][a]) - m])
    kb = int(table['chains'][b][len(table['chains'][b]) - m])
    rhs = {key: (kind, r) for key, kind, r in table['lines']}
    lines = []
    for key, kind, r in table['lines']:
        if key == ka:
            kind, r = rhs[kb]
        elif key == kb:
            kind, r = rhs[ka]
        lines.append((key, kind, r))
    return dict(table, lines=lines)


def quad_rows(set_seed, k, n, voc=None, lengths=(16, 16, 3, 3, 2), fmt='arrow'):
    """n quads at distance k: tokens (n, 4, 512), answer positions (n, 4), answer digit tokens (n, 4).
    Row order inside a quad: (table, A), (table, B), (swapped, A), (swapped, B)."""
    voc = voc or vocab()
    rng = np.random.default_rng((3535, int(set_seed), int(k), 0 if fmt == 'arrow' else 1))
    X = np.zeros((n, 4, ROW), dtype=np.int64)
    pos, ans = np.zeros((n, 4), dtype=np.int64), np.zeros((n, 4), dtype=np.int64)
    for i in range(n):
        perm = rng.permutation(len(lengths))
        ls = [lengths[j] for j in perm]
        longs = [c for c, L in enumerate(ls) if L == max(lengths)][:2]
        t = make_table(rng, ls, voc)
        s = swap_edges(t, longs[0], longs[1], (int(k) + 1) // 2)
        j = 0
        for tab in (t, s):
            for c in longs:
                toks, out = table_tokens(tab, voc, [(c, k)], fmt=fmt)
                X[i, j] = filler(rng, voc, toks)
                pos[i, j], ans[i, j] = out[0]
                j += 1
        if ans[i, 0] != ans[i, 3] or ans[i, 1] != ans[i, 2] or ans[i, 0] == ans[i, 1]:
            raise AssertionError('the edge swap must exchange the two answers')
    return X, pos, ans


def single_rows(set_seed, k, n, voc=None, chain_len=8, n_chains=5):
    """Train-form tables (gate (a)): one query per row at distance k on a random chain."""
    voc = voc or vocab()
    rng = np.random.default_rng((3536, int(set_seed), int(k)))
    X = np.zeros((n, ROW), dtype=np.int64)
    pos, ans = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    for i in range(n):
        t = make_table(rng, [chain_len] * n_chains, voc)
        toks, out = table_tokens(t, voc, [(int(rng.integers(n_chains)), k)])
        X[i] = filler(rng, voc, toks)
        pos[i], ans[i] = out[0]
    return X, pos, ans
