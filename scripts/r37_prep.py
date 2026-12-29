"""R37 data preparation (council R37: temp/council/R37/00_plan.md, 01_codex.md, 02_gemini.md), CPU only.

Sources (resources/r36_data_manifest.json, downloaded to --root):
  finemath  FineMath-4+ parquet; train shards 00000 / 00008 / 00016 / 00032 / 00048; shard 00063 -> cal / test 50 / 50
  opc       OpenCoder annealing algorithmic_corpus jsonl; family = first non-empty line that is not an import / include /
            comment / code fence (normalized words), or the normalized code when that line is generic; 90 / 5 / 5
  codeio    CodeI/O-PyEdu raw jsonl; one document per function: refcode, then 'assert <funcname>(<kwargs>) == <output>'
            lines from the given ios (ast.literal_eval only, never executed); family = hash of the AST of refcode with
            every function / argument / local name canonicalized; 80 / 10 / 10; test / cal pairs for the paired probe
Exact duplicates (normalized text) are dropped across sources before the split.
Decontamination (a document touching any key is dropped; counts by source and reason in the report):
  text13   13-gram of normalized words vs the eval texts (3-task + LAMBADA requests, math requests, DCLM
           measurement / calibration rows decoded, CRUXEval code / input / output)
  skel12   word problems only (>= 12 words: GSM8K test, ASDiv, MathQA): numbers -> NUM, 12-gram of words
  arith    'what is <expression>?' with the same normalized expression as an arithmetic eval question
  win3     code: 3 consecutive normalized non-empty lines (>= 30 non-space chars) of a CRUXEval function
  tok12    code: 12-gram of GPT-NeoX token ids of a CRUXEval function
  ast      code: the canonical AST hash of a CRUXEval function
  Keys that hit more than --boiler documents of a 20k-document probe of the training sources are dropped as
  boilerplate (reported).
Packing: documents + EOS (id 0) cut into 512-token rows; FineMath / OPC as one continuous stream per split (rows may
start inside a document), CodeI/O whole documents per row (no document crosses a row; EOS padding), so every scored
output has its function and input in the same row. '.starts' marks the first token of every document (1) and EOS
padding (2, CodeI/O rows only).
FineWeb-Edu shard 001 (edu): calibration / test rows only (transfer measurement, not trained on).
Outputs under --out: <source>_<split>.bin (u4) / .starts (u1), codeio_<split>_pairs.jsonl, report.json, manifest.json.

  python -u scripts/r37_prep.py --root R36_ROOT --requests REQ.json --math-requests MATH.json.gz --rows ROWS_DIR
      --tokenizer TOKENIZER.json --out OUT [--workers 24] [--limit-docs N (smoke)]
"""
import argparse
import ast
import gzip
import hashlib
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROW, EOS = 512, 0
WORD = re.compile(r'[a-z0-9]+')
NUMRE = re.compile(r'\d+(?:[.,]\d+)*')
ARITH = re.compile(r'what is ([-0-9()+*/x ]+)\?')
QUOTAS = dict(finemath=dict(train=170_000, cal=1024, test=1024), opc=dict(train=200_000, cal=1024, test=1024),
              codeio=dict(train=70_000, cal=1024, test=1024), edu=dict(train=0, cal=1024, test=1024))
FM_TRAIN = ('00000', '00008', '00016', '00032', '00048')
FM_EVAL = '00063'
GENERIC = re.compile(r'^(def (main|solve|solution)\b|class solution\b|if __name__|int main\b|public class main\b)')


def resolve(path):
    """A runner #d destination can be a directory holding the one downloaded file (as in node_dot_data_prep)."""
    path = Path(path)
    if path.is_dir():
        inner = [x for x in path.iterdir() if x.is_file()]
        if len(inner) != 1:
            raise FileNotFoundError(f'{path}: {len(inner)} files inside')
        return inner[0]
    return path


def h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode('utf-8', 'ignore'), digest_size=8).digest(), 'little')


def words(t):
    return WORD.findall(t.lower())


def grams(ws, n):
    return {h64(' '.join(ws[i:i + n])) for i in range(len(ws) - n + 1)}


def skel(t):
    return words(NUMRE.sub(' num ', t.lower()))


def arith_keys(t):
    return {re.sub(r'\s+', '', m) for m in ARITH.findall(t.lower())}


def norm_lines(code):
    out = []
    for line in code.split('\n'):
        line = line.split('#', 1)[0].strip()
        if line:
            out.append(re.sub(r'\s+', ' ', line))
    return out


def win3(code):
    ls = norm_lines(code)
    return {h64('\n'.join(ls[i:i + 3])) for i in range(len(ls) - 2) if len(''.join(ls[i:i + 3]).replace(' ', '')) >= 30}


class _Canon(ast.NodeTransformer):
    def __init__(self):
        self.map = {}

    def _n(self, name):
        if name not in self.map:
            self.map[name] = f'v{len(self.map)}'
        return self.map[name]

    def visit_FunctionDef(self, node):
        node.name = self._n(node.name)
        self.generic_visit(node)
        return node

    def visit_arg(self, node):
        node.arg = self._n(node.arg)
        return node

    def visit_Name(self, node):
        import builtins
        if not hasattr(builtins, node.id):
            node.id = self._n(node.id)
        return node


def ast_key(code):
    try:
        tree = ast.parse(code)
    except Exception:
        return None
    for n in ast.walk(tree):  # drop docstrings / comments-as-strings
        if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Module)) and n.body and isinstance(n.body[0], ast.Expr) \
                and isinstance(getattr(n.body[0], 'value', None), ast.Constant) and isinstance(n.body[0].value.value, str):
            n.body = n.body[1:] or [ast.Pass()]
    return h64(ast.dump(_Canon().visit(tree), annotate_fields=False))


def tok12(ids):
    return {h64(','.join(map(str, ids[i:i + 12]))) for i in range(len(ids) - 11)}


# ---------------------------------------------------------------- references
def build_refs(a, tok):
    texts, problems, ariths, cx_codes = [], [], set(), []
    for path in (a.requests, a.math_requests):
        op = gzip.open if str(path).endswith('.gz') else open
        for r in json.load(op(path, 'rt'))['requests']:
            ctx, cont = ast.literal_eval(r['text']) if isinstance(r['text'], str) else r['text']
            t = ctx + cont
            texts.append(t)
            q = ctx.split('\n')[0]
            if q.lower().startswith('question: what is') and len(words(q)) < 12:
                ariths |= arith_keys(q)
            elif len(words(ctx)) >= 12 and path == a.math_requests:
                problems.append(ctx)
    if a.rows:
        from scripts.local_screen import load
        rows, ids, _ = load(Path(a.rows))
        for name in ('measurement', 'calibration'):
            for i in range(0, len(ids[name]), 64):
                for row in rows.batch(ids[name][i:i + 64], 'cpu').numpy():
                    texts.append(tok.decode(row.tolist()))
    cx = [json.loads(l) for l in open(resolve(a.cruxeval))]
    for r in cx:
        texts.append(r['code'] + '\n' + r['input'] + '\n' + r['output'])
        cx_codes.append(r['code'])
    refs = dict(text13=set(), skel12=set(), arith=ariths, win3=set(), tok12=set(), ast=set())
    for t in texts:
        refs['text13'] |= grams(words(t), 13)
    for t in problems:
        refs['skel12'] |= grams(skel(t), 12)
    for c in cx_codes:
        refs['win3'] |= win3(c)
        refs['tok12'] |= tok12(tok.encode(c).ids)
        k = ast_key(c)
        if k is not None:
            refs['ast'].add(k)
    return refs


def prune_boiler(a, refs, opc_files, cio, tok, box, probe=20_000):
    """Codex R37: drop CRUXEval code keys (win3 / tok12) that hit more than --boiler of a probe of training documents."""
    from collections import Counter
    cnt = {k: Counter() for k in ('win3', 'tok12')}
    n = 0
    gens = [opc_docs(f, probe // 6) for f in opc_files] + [codeio_docs(cio, probe // 2, 0, 1)]
    for g in gens:
        for _, text, _ in g:
            n += 1
            for k in win3(text) & refs['win3']:
                cnt['win3'][k] += 1
            for k in tok12(tok.encode(text).ids) & refs['tok12']:
                cnt['tok12'][k] += 1
    for kind, c in cnt.items():
        drop = {k for k, v in c.items() if v > a.boiler}
        refs[kind] -= drop
        box[kind] = dict(probe_docs=n, keys_hit=len(c), dropped_as_boilerplate=len(drop), kept=len(refs[kind]))
    print('BOILER', box, flush=True)


# ---------------------------------------------------------------- documents
def fm_docs(path, limit, cap=(60_000, 20_000)):
    import os
    import pyarrow.parquet as pq
    shard = re.search(r'train-(\d{5})-of', str(path)).group(1)
    cap = (int(os.environ.get('R37_FM_CAP', cap[0])), cap[1])  # R41 H1: a larger train cap for pretraining mixes
    cap = cap[0] if shard in FM_TRAIN else cap[1]  # 5 x 60k train documents are about 2x the 81,920 rows needed
    n = 0
    for batch in pq.ParquetFile(path).iter_batches(columns=['text'], batch_size=2048):
        for t in batch.column(0).to_pylist():
            if (limit and n >= limit) or n >= cap:
                return
            n += 1
            if shard in FM_TRAIN:
                split = 'train'
            else:
                split = 'cal' if h64(t[:512]) % 2 == 0 else 'test'
            yield split, t, None


def edu_docs(path, limit):
    import pyarrow.parquet as pq
    n = 0
    for batch in pq.ParquetFile(path).iter_batches(columns=['text'], batch_size=2048):
        for t in batch.column(0).to_pylist():
            if limit and n >= limit:
                return
            if n >= 40_000:  # 2 x 1024 rows of ~1k-token documents are plenty
                return
            n += 1
            yield ('cal' if h64(t[:512]) % 2 == 0 else 'test'), t, None


def opc_family(t):
    for line in t.split('\n'):
        s = line.strip()
        low = s.lower()
        if not s or low.startswith(('import ', 'from ', '#include', '#', '//', '```', 'using namespace', 'package ')):
            continue
        if GENERIC.match(low):
            break
        return 'L' + ' '.join(words(s))
    return 'C' + ' '.join(norm_lines(t))


def opc_docs(path, limit):
    n = 0
    with open(path) as f:
        for line in f:
            if limit and n >= limit:
                return
            n += 1
            r = json.loads(line)
            t = r['text'].strip('\n')
            u = h64(opc_family(t)) % 100
            yield ('train' if u < 90 else 'cal' if u < 95 else 'test'), t, None


def _kw(inp):
    if isinstance(inp, dict):
        return ', '.join(f'{k}={v!r}' for k, v in inp.items())
    return repr(inp)


def codeio_doc(r):
    try:
        ios = ast.literal_eval(r['ios']) if isinstance(r['ios'], str) else r['ios']
    except Exception:
        return None
    code, fn = r['refcode'].rstrip(), r['funcname']
    lines, pairs = [], []
    for io in ios or []:
        if not isinstance(io, dict) or 'input' not in io or 'output' not in io:
            continue
        call, out = f'{fn}({_kw(io["input"])})', repr(io['output'])
        if len(call) > 200 or len(out) > 120:
            continue
        lines.append(f'assert {call} == {out}')
        pairs.append((call, out, type(io['output']).__name__))
        if len(lines) >= 8:
            break
    if not lines:
        return None
    return code + '\n\n' + '\n'.join(lines) + '\n', dict(code=code, ios=pairs)


def codeio_docs(path, limit, part, parts):
    n = 0
    with open(path) as f:
        for i, line in enumerate(f):
            if i % parts != part:
                continue
            if limit and n >= limit:
                return
            n += 1
            try:
                r = json.loads(line)
            except Exception:
                continue
            d = codeio_doc(r)
            if d is None:
                continue
            k = ast_key(r['refcode'])
            u = (k if k is not None else h64(' '.join(norm_lines(r['refcode'])))) % 100
            yield ('train' if u < 80 else 'cal' if u < 90 else 'test'), d[0], d[1]


# ---------------------------------------------------------------- worker
_REFS, _TOK = None, None


def _init(refs_path, tok_path):
    global _REFS, _TOK
    import pickle
    from tokenizers import Tokenizer
    _REFS = pickle.load(open(refs_path, 'rb'))
    _TOK = Tokenizer.from_file(str(tok_path))


def hits(kind, text, ids):
    r = _REFS
    out = []
    if grams(words(text), 13) & r['text13']:
        out.append('text13')
    if kind in ('finemath', 'edu'):
        if grams(skel(text), 12) & r['skel12']:
            out.append('skel12')
        if arith_keys(text) & r['arith']:
            out.append('arith')
    if kind in ('opc', 'codeio'):
        if win3(text) & r['win3']:
            out.append('win3')
        if tok12(ids) & r['tok12']:
            out.append('tok12')
        if kind == 'codeio' or text.lstrip().startswith(('def ', 'class ')):
            k = ast_key(text)
            if k is not None and k in r['ast']:
                out.append('ast')
    return out


def work(job):
    kind, path, limit, part, parts = job
    gen = dict(finemath=lambda: fm_docs(path, limit), opc=lambda: opc_docs(path, limit), edu=lambda: edu_docs(path, limit),
               codeio=lambda: codeio_docs(path, limit, part, parts))[kind]()
    res = dict(kind=kind, path=str(path), docs={}, dropped={}, seen=set(), meta={})
    for split, text, meta in gen:
        key = h64(re.sub(r'\s+', ' ', text.strip().lower()))
        if key in res['seen']:
            res['dropped']['dup_in_file'] = res['dropped'].get('dup_in_file', 0) + 1
            continue
        res['seen'].add(key)
        ids = _TOK.encode(text).ids
        why = hits(kind, text, ids)
        if why:
            for w in why:
                res['dropped'][w] = res['dropped'].get(w, 0) + 1
            continue
        res['docs'].setdefault(split, []).append((key, np.asarray(ids + [EOS], dtype=np.uint32)))
        if meta is not None and split != 'train':
            res['meta'].setdefault(split, []).append((key, meta))
    return res


# ---------------------------------------------------------------- packing
def pack_stream(docs, n_rows):
    toks = np.concatenate([d for d in docs]) if docs else np.zeros(0, np.uint32)
    starts = np.zeros(len(toks), np.uint8)
    at = 0
    for d in docs:
        starts[at] = 1
        at += len(d)
    n = min(n_rows, len(toks) // ROW)
    return toks[:n * ROW].reshape(n, ROW), starts[:n * ROW].reshape(n, ROW)


def pack_whole(docs, n_rows):
    """Whole documents per row, EOS padding; '.starts' = 2 on padding positions (masked at evaluation)."""
    rows, srows, cur, cst = [], [], [], []
    for d in docs:
        if len(d) > ROW:
            continue
        if len(cur) + len(d) > ROW:
            rows.append(cur + [EOS] * (ROW - len(cur)))
            srows.append(cst + [2] * (ROW - len(cst)))
            cur, cst = [], []
            if len(rows) >= n_rows:
                break
        cst += [1] + [0] * (len(d) - 1)
        cur += d.tolist()
    return np.asarray(rows, np.uint32).reshape(-1, ROW), np.asarray(srows, np.uint8).reshape(-1, ROW)


def pairs_for(meta, tok, rng, n_max):
    """One pair per test / cal function: two ios with different outputs of the same type and token length, outputs not
    copied from the input (Codex R36 / R37)."""
    out = []
    for key, m in meta:
        cand = [(c, o, ty, len(tok.encode(' ' + o + '\n').ids)) for c, o, ty in m['ios'] if o not in c]
        best = None
        for i in range(len(cand)):
            for j in range(i + 1, len(cand)):
                a, b = cand[i], cand[j]
                if a[1] != b[1] and a[2] == b[2] and a[3] == b[3]:
                    best = (a, b)
                    break
            if best:
                break
        if best:
            out.append(dict(family=key, code=m['code'], call_a=best[0][0], out_a=best[0][1], call_b=best[1][0], out_b=best[1][1]))
        if len(out) >= n_max:
            break
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--requests', type=Path, required=True)
    p.add_argument('--math-requests', type=Path, required=True)
    p.add_argument('--rows', default=None)
    p.add_argument('--cruxeval', type=Path, default=None)
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=24)
    p.add_argument('--limit-docs', type=int, default=0)
    p.add_argument('--codeio-parts', type=int, default=24)
    p.add_argument('--boiler', type=int, default=20, help='a CRUXEval key hitting more probe documents is boilerplate')
    p.add_argument('--opc-files', type=int, default=12, help='OpenCoder files read (12 of 54 hold about 2x the rows needed)')
    p.add_argument('--quota-opc', type=int, default=0, help='R41 H1: OpenCoder train rows (default: QUOTAS)')
    p.add_argument('--quota-finemath', type=int, default=0, help='R41 H1: FineMath train rows (default: QUOTAS)')
    p.add_argument('--fm-cap', type=int, default=0, help='R41 H1: FineMath documents read per train shard (default 60,000)')
    a = p.parse_args()
    if a.quota_opc:
        QUOTAS['opc']['train'] = a.quota_opc
    if a.quota_finemath:
        QUOTAS['finemath']['train'] = a.quota_finemath
    if a.fm_cap:
        import os
        os.environ['R37_FM_CAP'] = str(a.fm_cap)  # read by fm_docs in the (forked) workers
    a.cruxeval = a.cruxeval or a.root/'cruxeval-org--cruxeval'/'test.jsonl'
    import pickle
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(a.tokenizer))
    a.out.mkdir(parents=True, exist_ok=True)
    refs = build_refs(a, tok)
    rp = a.out/'refs.pkl'
    pickle.dump(refs, open(rp, 'wb'))
    print('REFS', {k: len(v) for k, v in refs.items()}, flush=True)
    fm = [resolve(x) for x in sorted((a.root/'HuggingFaceTB--finemath'/'finemath-4plus').glob('train-*.parquet'))]
    opc = sorted((a.root/'OpenCoder-LLM--opc-annealing-corpus'/'algorithmic_corpus').glob('*.jsonl'),
                 key=lambda x: int(x.stem))[:a.opc_files]
    opc = [resolve(x) for x in opc]
    cio = resolve(a.root/'hkust-nlp--CodeIO-PyEdu-Reasoning-Raw'/'0_368500_filtered_v2_ds25.sced.jsonl')
    edu = resolve(a.root/'HuggingFaceFW--fineweb-edu'/'sample'/'10BT'/'001_00000.parquet')
    jobs = [('finemath', f, a.limit_docs, 0, 1) for f in fm] + [('opc', f, a.limit_docs, 0, 1) for f in opc] + \
           [('codeio', cio, a.limit_docs, i, a.codeio_parts) for i in range(a.codeio_parts)] + [('edu', edu, a.limit_docs, 0, 1)]
    prune_boiler(a, refs, opc[:3], cio, tok, report_box := {})
    docs = {k: {s: [] for s in ('train', 'cal', 'test')} for k in QUOTAS}
    meta = {s: [] for s in ('cal', 'test')}
    report = dict(dropped={}, seen={}, files=len(jobs), boilerplate=report_box)
    pickle.dump(refs, open(rp, 'wb'))  # after pruning
    seen_all = set()
    with Pool(a.workers, initializer=_init, initargs=(str(rp), str(a.tokenizer))) as pool:
        for res in pool.imap(work, jobs):  # file order: deterministic
            kind = res['kind']
            for why, n in res['dropped'].items():
                report['dropped'].setdefault(kind, {}).setdefault(why, 0)
                report['dropped'][kind][why] += n
            for split, lst in res['docs'].items():
                for key, arr in lst:
                    if key in seen_all:
                        report['dropped'].setdefault(kind, {}).setdefault('dup_across', 0)
                        report['dropped'][kind]['dup_across'] += 1
                        continue
                    seen_all.add(key)
                    docs[kind][split].append(arr)
            for split, lst in res['meta'].items():
                meta[split] += [(k, m) for k, m in lst]
            print('DONE', kind, Path(res['path']).name, {s: len(v) for s, v in docs[kind].items()}, flush=True)
    rng = np.random.default_rng(20261229)
    man = dict(created='R37 (29 Dec 2026)', quotas=QUOTAS, files={})
    for kind, by in docs.items():
        for split, lst in by.items():
            order = rng.permutation(len(lst))
            lst = [lst[i] for i in order]
            X, S = (pack_whole if kind == 'codeio' else pack_stream)(lst, QUOTAS[kind][split])
            stem = a.out/f'{kind}_{split}'
            X.astype('<u4').tofile(str(stem) + '.bin')
            S.astype('u1').tofile(str(stem) + '.starts')
            man['files'][f'{kind}_{split}'] = dict(rows=int(len(X)), docs=len(lst), tokens=int(len(X) * ROW),
                                                   sha256=hashlib.sha256(X.astype('<u4').tobytes()).hexdigest())
            print('PACKED', kind, split, len(lst), 'docs ->', len(X), 'rows', flush=True)
    for split in ('cal', 'test'):
        pr = pairs_for(meta[split], tok, rng, 4096)
        with open(a.out/f'codeio_{split}_pairs.jsonl', 'w') as f:
            for x in pr:
                f.write(json.dumps(x) + '\n')
        man['files'][f'codeio_{split}_pairs'] = dict(pairs=len(pr))
        print('PAIRS', split, len(pr), flush=True)
    report['refs'] = {k: len(v) for k, v in refs.items()}
    (a.out/'report.json').write_text(json.dumps(report, indent=1) + '\n')
    (a.out/'manifest.json').write_text(json.dumps(man, indent=1) + '\n')
    print('REPORT', json.dumps(report['dropped']), flush=True)


if __name__ == '__main__':
    main()
