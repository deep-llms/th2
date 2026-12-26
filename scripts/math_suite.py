"""Math downstream suite (user, 16 Dec: looped models are usually strong at math; downstream still rises at r4 while NLL
is flat, so check math at r1 / r2 / r4 / r8).

Tasks (zero-shot, context 512, likelihood only; our 57M models cannot generate a GSM8K chain of thought):
  arithmetic_{1dc,2da,2dm,2ds,3da,3ds,4da,4ds,5da,5ds}  lm-eval 0.4.13 templates, acc = the answer is the greedy output
  asdiv                                                    lm-eval 0.4.13 template, acc = greedy answer (as in the
                                                           harness, the answer follows "Answer:" with no space)
  mathqa                                                   lm-eval 0.4.13 template, 5-way multiple choice (acc, acc_norm)
  gsm8k_gold                                               the gold GSM8K test solution (calculator annotations <<..>>
                                                           removed) after "Question: ...\\nAnswer:"; nats per token
Pinned inputs: resources/downstream_math_20261216.json (HF revisions + sha256). Requests use the same capture bridge as
the nine-task suite (eval.a2_request_bridge); scores come from scripts/local_downstream.py score --suite math (or the
node queue), so they are exactly the scorer the 3-task numbers use.
  prepare  (train_env)  python -I scripts/math_suite.py prepare --tokenizer DIR --dataset-root DIR --output requests_math.json
  items    (train_env)  python -I scripts/math_suite.py items --requests requests_math.json --dataset-root DIR --tokenizer DIR
                                  --scores <run>/downstream_scores{_rK}_math.json [...]   (writes downstream_items*_math.npz/json)
  pairs    (any)        python -I scripts/math_suite.py pairs --pair NAME ARM_DIRS REF_DIRS [--tag _r2_math --ref-tag _math]
"""
import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MANIFEST = ROOT/'resources/downstream_math_20261216.json'
ARITH = tuple(f'arithmetic_{k}' for k in ('1dc', '2da', '2dm', '2ds', '3da', '3ds', '4da', '4ds', '5da', '5ds'))
TASKS = ARITH + ('asdiv', 'mathqa', 'gsm8k_gold')
COUNTS = {**{t: 2000 for t in ARITH}, 'asdiv': 2305, 'mathqa': 2985, 'gsm8k_gold': 1319}
FOLDERS = ('arithmetic', 'asdiv', 'mathqa')


def _gsm8k_target(doc):
    # lm-eval 0.4.13 joins loglikelihood requests as (context, target) with no delimiter, so the space is in the target
    return ' ' + re.sub(r'<<[^>]*>>', '', doc['answer'])


def _configs(paths):
    from importlib.metadata import version
    from lm_eval.tasks import TaskManager
    from lm_eval.tasks._yaml_loader import load_yaml
    import lm_eval
    if version('lm-eval') != '0.4.13':
        raise ValueError('Require lm-eval==0.4.13')
    root = Path(lm_eval.__file__).parent/'tasks'
    manager = TaskManager(include_defaults=False, include_path=[str(root/f) for f in FOLDERS])
    configs = []
    for name in TASKS[:-1]:
        config = load_yaml(manager.task_index[name].yaml_path, resolve_func=True)
        if config['output_type'] not in ('loglikelihood', 'multiple_choice'):
            raise ValueError('likelihood tasks only')
        configs.append({**config, **paths[name]})
    configs.append(dict(task='gsm8k_gold', **paths['gsm8k_gold'], output_type='loglikelihood', test_split='test',
                        doc_to_text=lambda d: f"Question: {d['question']}\nAnswer:", doc_to_target=_gsm8k_target,
                        target_delimiter='', metric_list=[dict(metric='acc', aggregation='mean', higher_is_better=True)],
                        metadata=dict(version=1.0)))
    return manager, configs


def _evaluate(tokenizer, dataset_root, prepared=None, scored=None):
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      HF_HUB_DISABLE_TELEMETRY='1')
    from transformers import AutoTokenizer
    from lm_eval import evaluator
    from eval.a2_request_bridge import make_bridge
    from eval.benchmark_data import local_dataset_paths
    from eval.kv_harness import file_hash
    spec = json.loads((ROOT/'resources/a2_inputs_20261028.json').read_text())
    hashes = spec['tokenizer_provenance']['gpt_neox']['files']
    for name, expected in hashes.items():
        if file_hash(Path(tokenizer)/name) != expected:
            raise ValueError('Tokenizer checksum mismatch')
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    manager, configs = _configs(local_dataset_paths(dataset_root, MANIFEST))
    bridge = make_bridge(tok, prepared=prepared, scored=scored)
    protocol = dict(tasks=list(TASKS), max_length=512, num_fewshot=0, seed=42, manifest_sha256=file_hash(MANIFEST),
                    tokenizer_files=hashes, gsm8k='gold solution, <<..>> removed, "Question: q\\nAnswer:" + " " + solution')
    result = evaluator.simple_evaluate(model=bridge, tasks=configs, num_fewshot=0, random_seed=42, numpy_random_seed=42,
                                       torch_random_seed=42, fewshot_random_seed=42, log_samples=True,
                                       apply_chat_template=False, bootstrap_iters=0, task_manager=manager)
    return bridge, protocol, result


def _prepare(a):
    from eval.a2_request_bridge import RequestsCaptured, digest
    import eval.a2_request_bridge as bridge_mod
    out = Path(a.output)
    if out.exists():
        raise SystemExit('Output exists')
    holder = {}
    real = bridge_mod.make_bridge

    def keep(*args, **kw):
        holder['b'] = real(*args, **kw)
        return holder['b']
    bridge_mod.make_bridge = keep
    try:
        _evaluate(a.tokenizer, a.dataset_root)
    except RequestsCaptured:
        pass
    else:
        raise SystemExit('Expected request capture')
    finally:
        bridge_mod.make_bridge = real
    from eval.kv_harness import file_hash
    captured = holder['b'].captured
    protocol = dict(tasks=list(TASKS), max_length=512, num_fewshot=0, seed=42, manifest_sha256=file_hash(MANIFEST))
    result = {**captured, 'protocol': protocol, 'protocol_sha256': digest(protocol)}
    out.write_text(json.dumps(result, allow_nan=False) + '\n')
    print('REQUESTS', len(captured['requests']), captured['request_sha256'])


def _pair(sample):
    """(context, continuation) strings of a one-request sample, as lm-eval 0.4.13 logs them."""
    (context, continuation), = _args(sample)
    return context, continuation


def items(a):
    import numpy as np
    prepared = json.loads(Path(a.requests).read_text())
    ntok = {tuple(r['text']): len(r['continuation']) for r in prepared['requests']}
    for f in a.scores:
        f = Path(f)
        tag = f.name[len('downstream_scores'):-len('.json')]
        out = f.parent/f'downstream_items{tag}.npz'
        if out.exists() and not a.force:
            continue
        scored = json.loads(f.read_text())
        _, _, result = _evaluate(a.tokenizer, a.dataset_root, prepared=prepared, scored=scored)
        arrays, summary = {}, {}
        for task in TASKS:
            rows = sorted(result['samples'][task], key=lambda r: r['doc_id'])
            if len(rows) != COUNTS[task] or len({r['doc_id'] for r in rows}) != COUNTS[task]:
                raise ValueError(f'coverage {task}')
            if task == 'gsm8k_gold':
                ll = np.array([float(r['filtered_resps'][0][0]) for r in rows])
                nt = np.array([ntok[_pair(r)] for r in rows])
                arrays['gsm8k_gold_ll'], arrays['gsm8k_gold_ntok'] = ll, nt
                summary['gsm8k_gold_nll_per_token'] = float(-ll.sum() / nt.sum())
            else:
                arrays[f'{task}_acc'] = np.array([float(r['acc']) for r in rows])
                if task != 'mathqa':  # the gold answer's log-likelihood (continuous; accuracy is near 0 at our scale)
                    arrays[f'{task}_ll'] = np.array([float(r['filtered_resps'][0][0]) for r in rows])
                    summary[f'{task}_answer_nll'] = float(-arrays[f'{task}_ll'].mean())
                summary[f'{task}_acc'] = float(arrays[f'{task}_acc'].mean())
                if task == 'mathqa':
                    arrays['mathqa_acc_norm'] = np.array([float(r['acc_norm']) for r in rows])
                    summary['mathqa_acc_norm'] = float(arrays['mathqa_acc_norm'].mean())
        summary['arithmetic_mean_acc'] = float(np.mean([summary[f'{t}_acc'] for t in ARITH]))
        summary['arithmetic_mean_answer_nll'] = float(np.mean([summary[f'{t}_answer_nll'] for t in ARITH]))
        np.savez_compressed(out, **arrays)
        (f.parent/f'downstream_summary{tag}.json').write_text(json.dumps(summary, indent=1) + '\n')
        print('ITEMS', f.parent.parent.name, f.parent.name, tag, json.dumps({k: round(v, 4) for k, v in summary.items()
                                                                            if not k.startswith('arithmetic_') or 'mean' in k}), flush=True)


def meta(a):
    """Map every request to its task / doc / choice by an lm-eval replay of index-coded scores (request i scores -(i+1)),
    so the node can turn raw scores into the same items without lm-eval or the datasets (compact())."""
    import numpy as np
    prepared = json.loads(Path(a.requests).read_text())
    n = len(prepared['requests'])
    fake = dict(request_sha256=prepared['request_sha256'], scores=[[-(i + 1.), False] for i in range(n)])
    _, _, result = _evaluate(a.tokenizer, a.dataset_root, prepared=prepared, scored=fake)
    out, seen = {}, set()
    for task in TASKS:
        rows = sorted(result['samples'][task], key=lambda r: r['doc_id'])
        if len(rows) != COUNTS[task]:
            raise ValueError(f'coverage {task}')
        if task == 'mathqa':
            idx = np.array([[int(-v[0] - 1) for v in r['filtered_resps']] for r in rows])
            gold = np.array([int(r['target']) for r in rows])
            clen = np.array([[float(len(c[1]) - 1) for c in _args(r)] for r in rows])  # lm-eval acc_norm: len(choice)
            if not all(c[1].startswith(' ') for r in rows for c in _args(r)):
                raise ValueError('mathqa choices without the delimiter')
            out.update(mathqa_idx=idx, mathqa_gold=gold, mathqa_len=clen)
        else:
            idx = np.array([int(-r['filtered_resps'][0][0] - 1) for r in rows])
            out[f'{task}_idx'] = idx
            if task == 'gsm8k_gold':
                out['gsm8k_gold_ntok'] = np.array([len(prepared['requests'][i]['continuation']) for i in idx])
        seen.update(np.asarray(out[f'{task}_idx']).ravel().tolist())
    if seen != set(range(n)):
        raise ValueError('requests not covered exactly once')
    np.savez_compressed(a.output, request_sha256=np.array(prepared['request_sha256']), **out)
    print('META', a.output, n)


def _args(sample):
    args = sample['arguments']
    if isinstance(args, dict):
        args = [tuple(v.values()) for v in args.values()]
    return args


def compact(scores, meta_path):
    """items() without lm-eval: per-doc arrays from raw [loglik, greedy] scores and the request map (meta())."""
    import numpy as np
    m = np.load(meta_path)
    if str(m['request_sha256']) != scores['request_sha256']:
        raise ValueError('scores / meta request mismatch')
    ll = np.array([s[0] for s in scores['scores']], dtype=np.float64)
    greedy = np.array([s[1] for s in scores['scores']], dtype=bool)
    arrays, summary = {}, {}
    for task in TASKS:
        if task == 'mathqa':
            lls = ll[m['mathqa_idx']]
            arrays['mathqa_acc'] = (np.argmax(lls, 1) == m['mathqa_gold']).astype(float)
            arrays['mathqa_acc_norm'] = (np.argmax(lls / m['mathqa_len'], 1) == m['mathqa_gold']).astype(float)
            summary['mathqa_acc'], summary['mathqa_acc_norm'] = float(arrays['mathqa_acc'].mean()), float(arrays['mathqa_acc_norm'].mean())
        elif task == 'gsm8k_gold':
            arrays['gsm8k_gold_ll'], arrays['gsm8k_gold_ntok'] = ll[m['gsm8k_gold_idx']], m['gsm8k_gold_ntok']
            summary['gsm8k_gold_nll_per_token'] = float(-arrays['gsm8k_gold_ll'].sum() / arrays['gsm8k_gold_ntok'].sum())
        else:
            arrays[f'{task}_acc'] = greedy[m[f'{task}_idx']].astype(float)
            arrays[f'{task}_ll'] = ll[m[f'{task}_idx']]
            summary[f'{task}_acc'] = float(arrays[f'{task}_acc'].mean())
            summary[f'{task}_answer_nll'] = float(-arrays[f'{task}_ll'].mean())
    summary['arithmetic_mean_acc'] = float(np.mean([summary[f'{t}_acc'] for t in ARITH]))
    summary['arithmetic_mean_answer_nll'] = float(np.mean([summary[f'{t}_answer_nll'] for t in ARITH]))
    return arrays, summary


def node_score(a):
    """Node queue stage: score at one depth (the 3-task scorer), then keep only the compact items (~0.1 MB)."""
    import numpy as np
    from scripts.local_downstream import score
    ev, tx = None, ''
    if getattr(a, 'cfg', None):  # 26 Dec: a test-time override (node_depthx_probe syntax, e.g. ev:cac_tau=1), files tagged
        from scripts.node_depthx_probe import parse_cfg
        ev = parse_cfg(a.cfg, None)
        tx = '_' + a.cfg.replace('@', 'at').replace(':', '-').replace('/', '~').replace(',', '+').replace('=', '-')
    score(Path(a.base), a.seed, a.arm, a.requests, a.steps, 'math', ev=ev, tag_extra=tx)
    run = Path(a.base)/f's{a.seed}'/a.arm
    tag = f'_r{a.steps}_math{tx}'
    f = run/f'downstream_scores{tag}.json'
    arrays, summary = compact(json.loads(f.read_text()), a.meta)
    # answer ll in float16 (|ll| < 60, so < 0.03 nats error per item; means over thousands), GSM8K sums in float32
    half = {k: (v.astype(np.float32) if k == 'gsm8k_gold_ll' else v.astype(np.float16) if k.endswith('_ll')
                else v.astype(np.int16) if k.endswith('ntok') else v.astype(bool)) for k, v in arrays.items()}
    np.savez_compressed(run/f'downstream_items{tag}.npz', **half)
    (run/f'downstream_summary{tag}.json').write_text(json.dumps(summary, indent=1) + '\n')
    f.unlink()
    print('MATH_ITEMS', a.seed, a.arm, tag, json.dumps({k: round(v, 4) for k, v in summary.items() if 'mean' in k or not k.startswith('arith')}), flush=True)


METRICS = (('arith (10 tasks, acc %)', ['%s_acc' % t for t in ARITH], 100),
           ('asdiv (acc %)', ['asdiv_acc'], 100),
           ('mathqa (acc_norm %)', ['mathqa_acc_norm'], 100))


def pairs(a):
    import numpy as np
    for name, arms, refs in a.pair:
        arms, refs = arms.split(','), refs.split(',')
        if len(arms) != len(refs):
            raise SystemExit('seed lists differ')
        A = [np.load(Path(d)/f'downstream_items{a.tag}.npz') for d in arms]
        B = [np.load(Path(d)/f'downstream_items{a.ref_tag}.npz') for d in refs]
        # 16 Dec: the item-paired CI pools items over seeds and ignores seed variance; it is only meaningful for depths
        # of the SAME checkpoints. Between different models the per-seed differences decide (they flip sign for the
        # answer-NLL metrics), so each metric also prints its per-seed values.
        parts = []
        for label, keys, scale in METRICS:
            per = [np.concatenate([x[k].astype(float) - y[k].astype(float) for k in keys]) * scale for x, y in zip(A, B)]
            d = np.concatenate(per)
            parts.append(f'{label} {d.mean():+.2f} ± {1.96 * d.std(ddof=1) / math.sqrt(len(d)):.2f} '
                         f'[{" / ".join(f"{v.mean():+.2f}" for v in per)}]')
        for label, keys in (('arith answer NLL', ['%s_ll' % t for t in ARITH]), ('asdiv answer NLL', ['asdiv_ll'])):
            per = [-np.concatenate([x[k].astype(float) - y[k].astype(float) for k in keys]) for x, y in zip(A, B)]
            d = np.concatenate(per)
            parts.append(f'{label} {d.mean():+.3f} ± {1.96 * d.std(ddof=1) / math.sqrt(len(d)):.3f} '
                         f'[{" / ".join(f"{v.mean():+.3f}" for v in per)}]')
        per = [(x['gsm8k_gold_ll'].astype(float) - y['gsm8k_gold_ll'].astype(float), float(x['gsm8k_gold_ntok'].sum()))
               for x, y in zip(A, B)]
        dl = np.concatenate([v for v, _ in per])
        nt = sum(n for _, n in per)
        parts.append(f'gsm8k gold NLL/tok {-dl.sum() / nt:+.4f} ± {1.96 * dl.std(ddof=1) * math.sqrt(len(dl)) / nt:.4f} '
                     f'[{" / ".join(f"{-v.sum() / n:+.4f}" for v, n in per)}]')
        print(f'{name:28s} n={len(arms)} (± = item CI; [per seed])  ' + '  |  '.join(parts))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='mode', required=True)
    q = sub.add_parser('prepare')
    q.add_argument('--tokenizer', required=True)
    q.add_argument('--dataset-root', required=True)
    q.add_argument('--output', required=True)
    q = sub.add_parser('items')
    q.add_argument('--requests', required=True)
    q.add_argument('--tokenizer', required=True)
    q.add_argument('--dataset-root', required=True)
    q.add_argument('--scores', nargs='+', required=True)
    q.add_argument('--force', action='store_true')
    q = sub.add_parser('meta')
    q.add_argument('--requests', required=True)
    q.add_argument('--tokenizer', required=True)
    q.add_argument('--dataset-root', required=True)
    q.add_argument('--output', required=True)
    q = sub.add_parser('node-score')
    q.add_argument('--base', required=True)
    q.add_argument('--seed', type=int, required=True)
    q.add_argument('--arm', required=True)
    q.add_argument('--requests', required=True)
    q.add_argument('--meta', required=True)
    q.add_argument('--steps', type=int, required=True)
    q.add_argument('--cfg', default=None, help='optional test-time override, e.g. ev:cac_tau=1')
    q = sub.add_parser('pairs')
    q.add_argument('--pair', nargs=3, action='append', required=True, metavar=('NAME', 'ARMS', 'REFS'))
    q.add_argument('--tag', default='_math')
    q.add_argument('--ref-tag', default=None)
    a = p.parse_args()
    if a.mode == 'prepare':
        _prepare(a)
    elif a.mode == 'items':
        items(a)
    elif a.mode == 'meta':
        meta(a)
    elif a.mode == 'node-score':
        node_score(a)
    else:
        a.ref_tag = a.tag if a.ref_tag is None else a.ref_tag
        pairs(a)


if __name__ == '__main__':
    main()
