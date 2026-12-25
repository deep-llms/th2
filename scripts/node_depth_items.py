"""Compact 3-task downstream items at extra test-time depths on the node (L244, user 16 Dec: downstream at r2 / r4).

The raw scores (1.7 MB JSON per depth) stay on the node; the bundle carries downstream_items_r<k>.npz with the fields
scripts/downstream_pairs.py reads ({task}_correct, plus id / gold / count / chars; no ll), computed exactly as
efficient_llm.warm_order.loop_screen_downstream.items does (first occurrence of a duplicated request text; acc_norm by
characters where the task's primary metric is acc_norm; LAMBADA = greedy match).
  build-meta (local)  python -I scripts/node_depth_items.py build-meta --requests requests.json --raw raw_template.json --output meta.npz
  node-score (node)   python scripts/node_depth_items.py node-score --base B --seed S --arm A --requests R --meta M --steps K
  verify (local)      python -I scripts/node_depth_items.py verify --meta M --requests R --scores S.json --items I.npz
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TASKS = ('hellaswag', 'piqa', 'arc_easy', 'lambada_openai')


def build_meta(a):
    import numpy as np
    from scripts.local_downstream import load_requests
    from efficient_llm.warm_order import loop_screen_downstream as lsd
    prepared = load_requests(a.requests)
    raw = json.loads(Path(a.raw).read_text())
    if raw['a2_metadata']['prepared_sha256'] != lsd.digest(prepared):
        raise ValueError('raw template is not the pinned requests')
    first = {}
    for i, r in enumerate(prepared['requests']):
        first.setdefault(tuple(r['text']), i)
    out = {}
    for task in TASKS:
        rows = sorted(raw['samples'][task], key=lambda r: r['doc_id'])
        idx, chars, gold = [], [], []
        for r in rows:
            idx.append([first[tuple(arg)] for arg in r['arguments']])
            if task == 'lambada_openai':
                chars.append([1]); gold.append(0)
            else:
                chars.append([len(c) for c in lsd.choices_of(task, r['doc'])]); gold.append(int(r['target']))
        width = max(len(x) for x in idx)
        I = np.full((len(rows), width), -1, dtype=np.int64)
        C = np.zeros((len(rows), width), dtype=np.int32)
        for k, (x, c) in enumerate(zip(idx, chars)):
            if len(x) != len(c):
                raise ValueError('Choice shape')
            I[k, :len(x)], C[k, :len(c)] = x, c
        if len(rows) != lsd.COUNTS[task]:
            raise ValueError('coverage ' + task)
        out.update({f'{task}_id': np.array([r['doc_id'] for r in rows]), f'{task}_idx': I, f'{task}_chars': C,
                    f'{task}_gold': np.array(gold, dtype=np.int16),
                    f'{task}_count': np.array([len(x) for x in idx], dtype=np.int16),
                    f'{task}_norm': np.array(lsd.PRIMARY[task] == 'acc_norm')})
    np.savez_compressed(a.output, request_sha256=np.array(prepared['request_sha256']), **out)
    print('META', a.output)


def compact(scores, meta_path):
    import numpy as np
    m = np.load(meta_path)
    if str(m['request_sha256']) != scores['request_sha256']:
        raise ValueError('scores / meta request mismatch')
    ll_all = np.array([s[0] for s in scores['scores']], dtype=np.float64)
    greedy = np.array([s[1] for s in scores['scores']], dtype=bool)
    arrays, summary = {}, {}
    for task in TASKS:
        I, C, gold, count = m[f'{task}_idx'], m[f'{task}_chars'], m[f'{task}_gold'], m[f'{task}_count']
        ll = np.where(I >= 0, ll_all[np.maximum(I, 0)], 0.)
        if task == 'lambada_openai':
            correct = greedy[I[:, 0]].astype(np.int8)
        else:
            vals = ll / np.where(C > 0, C, 1) if bool(m[f'{task}_norm']) else ll.copy()
            vals = np.where(I >= 0, vals, -np.inf)
            correct = (vals.argmax(1) == gold).astype(np.int8)
        arrays.update({f'{task}_id': m[f'{task}_id'], f'{task}_correct': correct, f'{task}_gold': gold,
                       f'{task}_ll': ll.astype(np.float32), f'{task}_chars': C, f'{task}_count': count})
        summary[task] = dict(metric='acc_norm' if bool(m[f'{task}_norm']) else 'acc', accuracy=float(correct.mean()),
                             items=int(len(correct)))
    return arrays, summary


def node_score(a):
    import numpy as np
    from scripts.local_downstream import score
    ev, tx = None, ''
    if getattr(a, 'cfg', None):  # 26 Dec: a test-time scheme (node_depthx_probe config syntax), files tagged _<cfg>
        from scripts.node_depthx_probe import parse_cfg
        ev = parse_cfg(a.cfg, None)
        if ev.get('_wrap') is not None or (ev.get('dyarn') is not None):
            raise SystemExit('--cfg: wrapper / rank configs are not supported for downstream')
        tx = '_' + a.cfg.replace('@', 'at').replace(':', '-').replace('/', '~').replace(',', '+').replace('=', '-')
    score(Path(a.base), a.seed, a.arm, a.requests, a.steps, ev=ev, tag_extra=tx)
    run = Path(a.base)/f's{a.seed}'/a.arm
    f = run/f'downstream_scores_r{a.steps}{tx}.json'
    arrays, summary = compact(json.loads(f.read_text()), a.meta)
    # without the per-choice ll (downstream_pairs reads only {task}_correct): ~10x smaller
    np.savez_compressed(run/f'downstream_items_r{a.steps}{tx}.npz', **{k: v for k, v in arrays.items() if not k.endswith('_ll')})
    (run/f'downstream_summary_r{a.steps}{tx}.json').write_text(json.dumps(dict(arm=a.arm, seed=a.seed, cfg=getattr(a, 'cfg', None), tasks=summary), indent=1) + '\n')
    f.unlink()
    print('DEPTH_ITEMS', a.seed, a.arm, a.steps, getattr(a, 'cfg', None), json.dumps({t: round(x['accuracy'], 4) for t, x in summary.items()}), flush=True)


def verify(a):
    import numpy as np
    arrays, _ = compact(json.loads(Path(a.scores).read_text()), a.meta)
    ref = np.load(a.items)
    for task in TASKS:
        for k in ('id', 'correct', 'gold', 'chars', 'count'):
            if not np.array_equal(arrays[f'{task}_{k}'], ref[f'{task}_{k}']):
                raise SystemExit(f'MISMATCH {task}_{k} {a.scores}')
        if np.abs(arrays[f'{task}_ll'] - ref[f'{task}_ll']).max() > 1e-3 * max(1., np.abs(ref[f'{task}_ll']).max()):
            raise SystemExit(f'MISMATCH {task}_ll')
    print('SAME', a.scores)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    q = sub.add_parser('build-meta')
    q.add_argument('--requests', required=True)
    q.add_argument('--raw', required=True)
    q.add_argument('--output', required=True)
    q = sub.add_parser('node-score')
    for k in ('--base', '--arm', '--requests', '--meta'):
        q.add_argument(k, required=True)
    q.add_argument('--seed', type=int, required=True)
    q.add_argument('--steps', type=int, required=True)
    q.add_argument('--cfg', default=None, help='optional test-time scheme, node_depthx_probe syntax (pi8, yarn8_0.25_1, ev:...)')
    q = sub.add_parser('verify')
    for k in ('--meta', '--scores', '--items'):
        q.add_argument(k, required=True)
    a = p.parse_args()
    dict(**{'build-meta': build_meta, 'node-score': node_score, 'verify': verify})[a.mode](a)


if __name__ == '__main__':
    main()
