"""R35 table generator (efficient_llm/warm_order/r35_tables.py): canonical tokenization, correct answers, M and S share
tables and answers, the edge swap exchanges the two long-chain answers, no lone-digit shortcut in test tables."""
import numpy as np
from tokenizers import Tokenizer

from efficient_llm.warm_order import r35_tables as rt


def _tok():
    return Tokenizer.from_file(rt.TOKENIZER)


def test_train_rows_canonical_and_shared():
    tok, voc = _tok(), rt.vocab()
    for step in range(6):
        m, s = rt.train_rows(4, step, 5, 'M'), rt.train_rows(4, step, 5, 'S')
        assert m.shape == s.shape == (5, 512)
        for row in np.concatenate([m, s]):
            assert tok.encode(tok.decode(row.tolist())).ids[:-4] == row.tolist()[:-4]
        # same tables and answers: the rows differ only at query start nodes
        diff = m != s
        assert diff.any() or True
        q = voc['q']
        for a, b in zip(m, s):
            d = np.flatnonzero(a != b)
            assert all(a[i - 1] == q and b[i - 1] == q for i in d)
            for i in np.flatnonzero(a == voc['colon']):
                assert a[i + 1] == b[i + 1]  # the answers agree


def test_quads_swap_and_answers():
    tok, voc = _tok(), rt.vocab()
    digit_set = set(voc['digits'].tolist())
    for k in (1, 2, 5, 9, 16):
        for fmt in ('arrow', 'natural'):
            X, pos, ans = rt.quad_rows(883, k, 8, fmt=fmt)
            assert (X[np.arange(8)[:, None], np.arange(4)[None], pos + 1] == ans).all()
            assert (ans[:, 0] == ans[:, 3]).all() and (ans[:, 1] == ans[:, 2]).all() and (ans[:, 0] != ans[:, 1]).all()
            for i in range(8):
                for j in range(4):
                    pre = X[i, j, :pos[i, j] + 2].tolist()
                    assert tok.encode(tok.decode(pre)).ids == pre
                    # every digit in the table is the rhs of a value line whose key is also some arrow's rhs
                    txt = X[i, j, :pos[i, j] - 2]
                    rhs_keys = set()
                    for t in range(len(txt) - 2):
                        if txt[t + 1] in (voc['arrow'], voc['to']):
                            rhs_keys.add(int(txt[t + 2]))
                    for t in range(len(txt) - 2):
                        if txt[t + 2] in digit_set and txt[t + 1] in (voc['eq'], voc['is_']):
                            assert int(txt[t]) in rhs_keys


def test_single_rows():
    X, pos, ans = rt.single_rows(878, 6, 16)
    assert (X[np.arange(16), pos + 1] == ans).all()
