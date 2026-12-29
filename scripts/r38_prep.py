"""R38 answer-loss pilot data (council R38: temp/council/R38/01_codex.md section 2; user 29 Dec: run the answer-loss
pilot, judge depth inside the trained range R1-R6). CPU only; no code is executed.

Source: OpenCoder opc-sft-stage2 educational_instruct (resources/r36_sft_manifest.json), fields code / entry_point /
testcase. One example per testcase of the form
    prompt  = code + '\\n\\nassert ' + CALL + ' =='       answer = ' ' + RHS + '\\n'
(the R37 CodeI/O probe format, scripts/r37_eval.py), tokenized separately (prompt, then answer) as in the probe.
A testcase is kept when it parses as `assert NAME(args) == RHS` with NAME the entry point, RHS a Python literal
(ast.literal_eval of the source text), the RHS text not inside the call text, the example <= 512 tokens and the answer
<= 48 tokens.
Split by the normalized entry-point name (lowercase, '_' removed; blake2b % 100): train < 90 <= cal < 95 <= test, so
all functions with one name share a split; a cal / test function whose canonical AST (r37_prep.ast_key) occurs in
train is dropped. Family = canonical AST of the code (the hash of the normalized lines when it does not parse).
Exact duplicates (code, call) are dropped. At most 2 examples per family (Codex R38).
Decontamination: a function is dropped when its canonical AST, or any win3 window (r37_prep.win3), matches a CRUXEval
function or a CodeI/O cal / test pair function of R37 (codeio_{cal,test}_pairs.jsonl).
Outputs under --out: {train,cal,test}.npz (ids flat u4, off (N + 1), plen (N), fam (N) u8 hash),
{cal,test}_pairs.jsonl (in-domain paired probe: one function, two calls with different answers of the same token
length and literal type), report.json, manifest.json.

  python -u scripts/r38_prep.py --edu EDU.parquet --cruxeval TEST.jsonl --r37 R37_OUT --tokenizer TOK.json --out OUT
"""
import argparse
import ast
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.r37_prep import ast_key, h64, norm_lines, resolve, win3  # noqa: E402

ROW, MAX_ANS, PER_FAM = 512, 48, 2


def parse_case(tc, entry):
    """'assert f(...) == RHS' -> (call text, rhs text, rhs type name) or None (never executed)."""
    try:
        tree = ast.parse(tc.strip())
    except Exception:
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        return None
    t = tree.body[0].test
    if not (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)):
        return None
    call, rhs = t.left, t.comparators[0]
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == entry):
        return None
    src = tc.strip()
    c, r = ast.get_source_segment(src, call), ast.get_source_segment(src, rhs)
    if not c or not r:
        return None
    try:
        val = ast.literal_eval(r)
    except Exception:
        return None
    r = r.strip()
    if r in c or len(c) > 300 or len(r) > 200:
        return None
    return c.strip(), r, type(val).__name__


def split_of(entry):
    u = h64(entry.lower().replace('_', '')) % 100
    return 'train' if u < 90 else 'cal' if u < 95 else 'test'


def main():
    a = argparse.ArgumentParser()
    for k in ('--edu', '--cruxeval', '--r37', '--tokenizer', '--out'):
        a.add_argument(k, type=Path, required=True)
    a.add_argument('--limit', type=int, default=0, help='smoke only: first N functions')
    a.add_argument('--pairs', type=int, default=4096)
    a = a.parse_args()
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(a.tokenizer))
    enc = lambda s: tok.encode(s).ids  # noqa: E731
    a.out.mkdir(parents=True, exist_ok=True)
    # references
    ref_ast, ref_win = set(), set()
    for line in open(resolve(a.cruxeval)):
        c = json.loads(line)['code']
        k = ast_key(c)
        if k is not None:
            ref_ast.add(k)
        ref_win |= win3(c)
    n_cio = 0
    for split in ('cal', 'test'):
        f = a.r37/f'codeio_{split}_pairs.jsonl'
        for line in open(f) if f.exists() else []:
            c = json.loads(line)['code']
            n_cio += 1
            k = ast_key(c)
            if k is not None:
                ref_ast.add(k)
            ref_win |= win3(c)
    edu = resolve(a.edu)
    t = pq.read_table(edu, columns=['code', 'entry_point', 'testcase']).to_pylist()
    if a.limit:
        t = t[:a.limit]
    drop = Counter()
    funcs = defaultdict(list)  # split -> [(fam, code, [(call, rhs, type)])]
    seen = set()
    for r in t:
        code, entry = (r['code'] or '').rstrip(), (r['entry_point'] or '').strip()
        if not code or not entry or not r['testcase']:
            drop['no_fields'] += 1
            continue
        k = ast_key(code)
        fam = k if k is not None else h64(' '.join(norm_lines(code)))
        if k is not None and k in ref_ast:
            drop['ast_ref'] += 1
            continue
        if win3(code) & ref_win:
            drop['win3_ref'] += 1
            continue
        cases = []
        for tc in r['testcase']:
            p = parse_case(tc, entry)
            if p is None:
                drop['case_unparsed'] += 1
                continue
            key = (h64(code), p[0])
            if key in seen:
                drop['case_dup'] += 1
                continue
            seen.add(key)
            cases.append(p)
        if cases:
            funcs[split_of(entry)].append((fam, code, cases))
    train_fams = {f for f, _, _ in funcs['train']}
    report = dict(source=str(edu), functions=len(t), refs=dict(ast=len(ref_ast), win3=len(ref_win), codeio_pairs=n_cio))
    man = dict(files={})
    for split in ('train', 'cal', 'test'):
        per_fam, ids, off, plen, fams, kinds = Counter(), [], [0], [], [], Counter()
        meta = []
        for fam, code, cases in funcs[split]:
            if split != 'train' and fam in train_fams:
                drop[f'{split}_ast_in_train'] += 1
                continue
            kept = []
            for call, rhs, ty in cases:
                if per_fam[fam] >= PER_FAM:
                    drop[f'{split}_family_cap'] += 1
                    break
                p, c = enc(code + '\n\nassert ' + call + ' =='), enc(' ' + rhs + '\n')
                if len(c) > MAX_ANS or len(p) + len(c) > ROW:
                    drop[f'{split}_too_long'] += 1
                    continue
                per_fam[fam] += 1
                ids += p + c
                off.append(len(ids))
                plen.append(len(p))
                fams.append(fam)
                kinds[ty] += 1
                kept.append((call, rhs, ty, len(c)))
            # the in-domain paired probe uses every parsed case of the function (not only the kept two)
            if split != 'train':
                meta.append((fam, code, [(c_, r_, ty_, len(enc(' ' + r_ + '\n'))) for c_, r_, ty_ in cases]))
        np.savez(a.out/f'{split}.npz', ids=np.asarray(ids, dtype=np.uint32), off=np.asarray(off, dtype=np.int64),
                 plen=np.asarray(plen, dtype=np.int32), fam=np.asarray(fams, dtype=np.uint64))
        n = len(plen)
        alen = np.diff(np.asarray(off)) - np.asarray(plen) if n else np.zeros(0)
        report[split] = dict(examples=n, families=len(per_fam), types=dict(kinds.most_common()),
                             mean_len=float(np.diff(off).mean()) if n else 0., mean_answer=float(alen.mean()) if n else 0.)
        man['files'][f'{split}.npz'] = dict(sha256=hashlib.sha256((a.out/f'{split}.npz').read_bytes()).hexdigest(), examples=n)
        if split != 'train':
            pairs = []
            for fam, code, cases in meta:
                best = None
                for i in range(len(cases)):
                    for j in range(i + 1, len(cases)):
                        x, y = cases[i], cases[j]
                        if x[1] != y[1] and x[2] == y[2] and x[3] == y[3]:
                            best = (x, y)
                            break
                    if best:
                        break
                if best:
                    pairs.append(dict(family=str(fam), code=code, call_a=best[0][0], out_a=best[0][1],
                                      call_b=best[1][0], out_b=best[1][1], type=best[0][2]))
                if len(pairs) >= a.pairs:
                    break
            with open(a.out/f'{split}_pairs.jsonl', 'w') as f:
                for x in pairs:
                    f.write(json.dumps(x) + '\n')
            report[split]['pairs'] = len(pairs)
            report[split]['pair_types'] = dict(Counter(x['type'] for x in pairs).most_common())
    report['dropped'] = dict(drop.most_common())
    (a.out/'report.json').write_text(json.dumps(report, indent=1) + '\n')
    (a.out/'manifest.json').write_text(json.dumps(man, indent=1) + '\n')
    print('REPORT', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
