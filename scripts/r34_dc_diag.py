"""R34 diagnostic (eval only; Claude brief + Codex 01): why does DC-full lower the NLL yet lower the 3-task downstream?

For one seed and each depth R in --depths, scores
  base   the M3 + sph1 base, as trained;
  dc     DC-full as trained (passes 1..R-1 draft, pass R commit with LoRA + anchor / state corrections);
  draft  DC-full with the commit pass forced to the draft phase (force_draft: the draft gains / gates R times, no LoRA,
         no corrections), which removes the commit operator only.
Per case: mean NLL on the 512 measurement rows, and downstream per item (HellaSwag / PIQA / ARC-Easy with each task's
own metric, acc_norm per character where primary; LAMBADA greedy match) with the margin = score of the gold choice minus
the best wrong choice (LAMBADA: gold log-likelihood). Saves one npz per case (no raw scores) and a JSON summary.
Checks: the normal cases must reproduce the stored downstream_items_r<R>.npz and summary.json NLL (mismatches counted).

  python -u scripts/r34_dc_diag.py --base RUN_ROOT --rows ROWS --requests REQ --meta META --seed 4 \
      --base-arm A --dc-arm B [--depths 1 8] --out DIR
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

T3 = ('hellaswag', 'piqa', 'arc_easy')


def margins(arrays, meta):
    out = {}
    for task in T3:
        ll, C, gold, I = arrays[f'{task}_ll'].astype(np.float64), meta[f'{task}_chars'], meta[f'{task}_gold'], meta[f'{task}_idx']
        vals = ll / np.where(C > 0, C, 1) if bool(meta[f'{task}_norm']) else ll.copy()
        vals = np.where(I >= 0, vals, -np.inf)
        g = vals[np.arange(len(gold)), gold]
        other = vals.copy()
        other[np.arange(len(gold)), gold] = -np.inf
        out[task] = g - other.max(1)
    out['lambada_openai'] = arrays['lambada_openai_ll'][:, 0].astype(np.float64)
    return out


def main():
    p = argparse.ArgumentParser()
    for k in ('--base', '--rows', '--requests', '--meta', '--out'):
        p.add_argument(k, type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--base-arm', required=True)
    p.add_argument('--dc-arm', required=True)
    p.add_argument('--depths', type=int, nargs='+', default=[1, 8])
    p.add_argument('--cases', nargs='+', default=['base', 'dc', 'draft'])
    p.add_argument('--device', default='cuda')
    p.add_argument('--limit', type=int, default=0, help='smoke only: score the first N requests / 4 rows, pad the rest')
    a = p.parse_args()
    from efficient_llm.warm_order.adaptation_runtime import measurement_runtime
    from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
    from efficient_llm.warm_order.loop_screen import SPECS, config_for, make_model, native_path
    from efficient_llm.warm_order.loop_screen_downstream import score_requests
    from scripts.anchor_long_study import score
    from scripts.local_downstream import load_requests
    from scripts.local_screen import load
    from scripts.node_depth_items import compact
    prepared = load_requests(a.requests)
    meta = np.load(a.meta)
    rows, ids, _ = load(a.rows)
    dev, reqs, mids = a.device, prepared['requests'], ids['measurement']
    if a.limit:
        reqs, mids = reqs[:a.limit], mids[:4]
    a.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for arm, cases in ((a.base_arm, [c for c in a.cases if c == 'base']), (a.dc_arm, [c for c in a.cases if c != 'base'])):
        if not cases:
            continue
        run = a.base/f's{a.seed}'/arm
        state = torch.load(run/'terminal.pt', map_location='cpu', weights_only=False)
        if state['arm'] != arm:
            raise ValueError('Checkpoint identity mismatch')
        model = make_model(config_for(arm), arm)
        model.load_state_dict(state['model'])
        model = model.to(dev).eval()
        model.passes = SPECS[arm].get('passes', 3)
        for q in model.parameters():
            q.requires_grad_(False)
        st = getattr(model, '_dc_state', None)
        if any(c != 'base' for c in cases) and (getattr(model, 'dc', None) is None or st is None or model.dc.kind != 'full'):
            raise SystemExit('not a DC-full checkpoint')
        path = native_path(arm)
        ref_nll = json.loads((run/'summary.json').read_text())['nll'] if (run/'summary.json').exists() else {}
        for R in a.depths:
            for case in cases:
                if case == 'draft':
                    st['force_draft'] = True
                model.eval_mode = dict(steps=int(R))
                try:
                    with torch.no_grad():
                        nll = float(np.mean(score(model, rows, mids, {'v': dict(path=path, skip=None)}, dev)['v']))
                        with measurement_runtime(dev), anchor_runtime(dev):
                            scores, _ = score_requests(model, path, reqs, dev)
                        scores = list(scores) + [[0., False]] * (len(prepared['requests']) - len(reqs))
                finally:
                    if st is not None:
                        st['force_draft'] = False
                    model.eval_mode = {}
                arrays, summ = compact(dict(request_sha256=prepared['request_sha256'], scores=scores), a.meta)
                mg = margins(arrays, meta)
                np.savez_compressed(a.out/f'{case}_r{R}.npz', **{f'{t}_correct': arrays[f'{t}_correct'] for t in T3 + ('lambada_openai',)},
                                    **{f'{t}_margin': mg[t].astype(np.float32) for t in mg})
                rec = dict(nll=nll, acc={t: x['accuracy'] for t, x in summ.items()},
                           acc3=float(np.mean([summ[t]['accuracy'] for t in T3])),
                           margin={t: float(np.mean(mg[t])) for t in mg})
                if case != 'draft':
                    rec['ref_nll'] = ref_nll.get(f'r{R}')
                    ref = run/f'downstream_items_r{R}.npz'
                    if ref.exists():
                        r = np.load(ref)
                        rec['item_mismatch'] = {t: int((r[f'{t}_correct'] != arrays[f'{t}_correct']).sum()) for t in T3 + ('lambada_openai',)}
                summary[f'{case}_r{R}'] = rec
                print(f's{a.seed} {case} R{R}: NLL {nll:.5f} (ref {rec.get("ref_nll")}) 3-task {100 * rec["acc3"]:.2f} '
                      f'margin ' + ' '.join(f'{t[:4]} {v:+.4f}' for t, v in rec['margin'].items()) +
                      (f' mismatch {rec["item_mismatch"]}' if 'item_mismatch' in rec else ''), flush=True)
                (a.out/'summary.json').write_text(json.dumps(dict(seed=a.seed, base_arm=a.base_arm, dc_arm=a.dc_arm, res=summary), indent=1) + '\n')
        del model
        if dev == 'cuda':
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
