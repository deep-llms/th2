"""Zero-shot downstream for local runs (B200 outage, 26 Nov 2026), same protocol as loop_screen_downstream_study.

Inputs: the lm-eval requests rebuilt locally (bit-identical to the pinned B200 file, sha 6282100c...), and a raw
sample template made once by lm-eval replay (eval.a2_requests replay, train_env with lm-eval 0.4.13) from any
local model's scores; items() reads only the template's sample structure (docs, arguments, gold), never its scores.
Scoring: score_requests in the FP32 measurement runtime, as on the B200.
  python scripts/local_downstream.py score --base <run dir> --seed 0 --arm <arm> --requests <requests.json>
  python scripts/local_downstream.py template --scored <scores.json> --requests <requests.json> --out <raw.json>
  python scripts/local_downstream.py items --base <run dir> --seed 0 --arm <arm> --requests ... --raw <raw.json>
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REQUESTS_SHA = '6282100c39545c6d14b219a4a6538e4ecf13b94a12b97c19c68c18c61a450091'
# 12 Dec (user: the B200 may be reset - score more downstream tasks on the checkpoints we have): ARC-Challenge,
# WinoGrande, OpenBookQA, SciQ, BoolQ from the pinned nine-task suite (resources/downstream_english_20261023.json,
# lm-eval 0.4.13, zero-shot, context 512); results go to *_x5 files
EXTRA_SHA = {'x5': '5aa65d693957ca49111ba9b05a245cb6eae525dc88685a79e0535378e6fed740',
             # 16 Dec (user: looped models are strong at math): scripts/math_suite.py requests (arithmetic, ASDiv,
             # MathQA, GSM8K gold solutions; pinned in resources/downstream_math_20261216.json)
             'math': '31531ca345d7e144bbab935edb79f63991b11e1438394b5ff3fc658fd741310b'}
EVAL_PY = '/home/users/thien/miniconda3/envs/train_env/bin/python'
DATA = '/disk/thuat/dot_data_20261126'


def load_requests(path, suite=''):
    from efficient_llm.warm_order.data import sha
    if sha(path) != (EXTRA_SHA[suite] if suite else REQUESTS_SHA):
        raise ValueError('Requests differ from the pinned file')
    return json.loads(Path(path).read_text())


def score(base, seed, arm, requests, steps=None, suite='', ev=None, tag_extra=''):
    import torch
    from efficient_llm.warm_order.adaptation_runtime import measurement_runtime
    from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
    from efficient_llm.warm_order.loop_screen import SPECS, config_for, make_model, native_path
    from efficient_llm.warm_order.loop_screen_downstream import digest, score_requests
    from efficient_llm.warm_order.model import Config
    prepared = load_requests(requests, suite)
    run = base/f's{seed}'/arm
    state = torch.load(run/'terminal.pt', map_location='cpu', weights_only=False)
    if state['arm'] != arm:
        raise ValueError('Checkpoint identity mismatch')
    model = make_model(config_for(arm), arm)
    model.load_state_dict(state['model'])
    model = model.to('cuda').eval()
    model.passes = SPECS[arm].get('passes', 3)
    if steps is not None:  # user (1 Dec): downstream at another test-time depth; results go to *_r<steps> files
        model.eval_mode = dict(steps=steps, **(ev or {}))  # 26 Dec: optional test-time scheme (node_depth_items --cfg)
    for p in model.parameters():
        p.requires_grad_(False)
    torch.set_num_threads(4)
    with measurement_runtime('cuda'), anchor_runtime('cuda'):
        scores, meta = score_requests(model, native_path(arm), prepared['requests'], 'cuda')
    out = dict(prepared_sha256=digest(prepared), request_sha256=prepared['request_sha256'],
               max_length=prepared['protocol']['max_length'], precision='fp32_no_autocast_no_tf32',
               likelihood_requests=len(prepared['requests']), scores=scores, meta=meta)
    tag = ('' if steps is None else f'_r{steps}') + (f'_{suite}' if suite else '') + tag_extra
    (run/f'downstream_scores{tag}.json').write_text(json.dumps(out) + '\n')
    print('SCORED', seed, arm, tag, json.dumps(meta), flush=True)


X5_DATA = '/disk/thuat/DOT/temp/downstream_20261023/data'  # the pinned nine-task suite's files (audited 23 Oct)


def template(scored, requests, out, suite=''):
    load_requests(requests, suite)
    if suite == 'x5':
        from efficient_llm.warm_order.loop_screen_downstream import TASKS_X5
        root, manifest, tasks = X5_DATA, 'resources/downstream_english_20261023.json', list(TASKS_X5)
    else:
        root, manifest, tasks = f'{DATA}/downstream', 'resources/warm_downstream_data_20261118.json', \
            ['hellaswag', 'piqa', 'arc_easy', 'lambada_openai']
    cmd = [EVAL_PY, '-m', 'eval.a2_requests', 'replay', '--tokenizer', f'{DATA}/tokenizer', '--dataset-root',
           root, '--manifest', manifest, '--tasks', *tasks, '--max-length', '512', '--prepared', str(requests),
           '--scored', str(scored), '--score-precision', 'fp32_no_autocast_no_tf32', '--output', str(out)]
    env = dict(__import__('os').environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1')
    subprocess.run(cmd, check=True, cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL)
    print('TEMPLATE', out, flush=True)


def accuracy(base, seed, arm, requests, raw, steps=None, suite='', tag_extra=''):
    from efficient_llm.warm_order.data import sha
    from efficient_llm.warm_order import loop_screen_downstream as lsd
    prepared = load_requests(requests, suite)
    run = base/f's{seed}'/arm
    tag = ('' if steps is None else f'_r{steps}') + (f'_{suite}' if suite else '') + tag_extra
    scores = json.loads((run/f'downstream_scores{tag}.json').read_text())['scores']
    kw = dict(expected_counts=lsd.COUNTS_X5, tasks=lsd.TASKS_X5, primary=lsd.PRIMARY_X5) if suite == 'x5' else {}
    summary = lsd.save_items(lsd.items(json.loads(Path(raw).read_text()), prepared, scores, **kw), run/f'downstream_items{tag}.npz')
    (run/f'downstream_summary{tag}.json').write_text(json.dumps(dict(arm=arm, seed=seed, tasks=summary, raw_template=str(raw),
                                                               raw_template_sha256=sha(raw)), indent=1) + '\n')
    print('DOWNSTREAM', seed, arm, json.dumps({t: round(v['accuracy'], 4) for t, v in summary.items()}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('score', 'template', 'items'))
    p.add_argument('--base', type=Path)
    p.add_argument('--seed', type=int)
    p.add_argument('--arm')
    p.add_argument('--requests', type=Path, default=Path(f'{DATA}/downstream/requests.json'))
    p.add_argument('--scored', type=Path)
    p.add_argument('--raw', type=Path, default=Path(f'{DATA}/downstream/raw_template.json'))
    p.add_argument('--out', type=Path)
    p.add_argument('--steps', type=int, help='score / items at this recurrence count (default: the native depth)')
    p.add_argument('--suite', default='', choices=('', 'x5', 'math'), help="'x5': the five extra pinned tasks (12 Dec); 'math': scripts/math_suite.py (16 Dec)")
    p.add_argument('--tag-extra', default='', help="R52: suffix for the output files (e.g. '_m9p135' for an eval-time block path)")
    a = p.parse_args()
    if a.action == 'score':
        score(a.base, a.seed, a.arm, a.requests, a.steps, a.suite, tag_extra=a.tag_extra)
    elif a.action == 'template':
        template(a.scored, a.requests, a.out, a.suite)
    else:
        accuracy(a.base, a.seed, a.arm, a.requests, a.raw, a.steps, a.suite, tag_extra=a.tag_extra)
