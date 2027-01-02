"""Per-row NLL of an LM checkpoint on the DCLM measurement rows, per test depth (council R57/68: the D2-Cap2 replication
needs sentence-level NLL for a paired bootstrap; scripts/lm_post_cap_eval.py only keeps the mean). Evaluation only.
Same model loading, rows (`measurement` split) and runtime as scripts/lm_post_cap_eval.py. Optional fixed test-time
CAC tau at every pass >= 2 (`--cac-tau 1` = the D2 read at tau 1; ignored by arms without cac).

  python -m scripts.lm_row_nll --rows DIR --run RUN --arm ARM --seed 5 --device cuda --output DIR [--cac-tau 1]
Writes OUTPUT/row_nll.npz (row_ids, per depth: mean token NLL per row, token counts) and OUTPUT/row_nll.json (means).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--arm', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--depths', type=int, nargs='+', default=[1, 2, 3, 4, 6, 8, 16, 32])
    p.add_argument('--cac-tau', type=float, default=None)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--device', default='cuda')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    import numpy as np
    import torch
    import scripts.loop_screen_study as loop
    from efficient_llm.warm_order.loop_screen import config_for, native_path
    from scripts.anchor_long_study import anchor_runtime, measurement_runtime
    from scripts.local_screen import load
    rows, ids, _ = load(Path(a.rows))
    model = loop.build(config_for(a.arm), a.arm, a.device, a.seed)
    state = torch.load(Path(a.run) / 'terminal.pt', map_location=a.device, weights_only=False)
    if state.get('arm') not in (None, a.arm) or state.get('seed') not in (None, a.seed):
        raise SystemExit(f"checkpoint is {state.get('arm')} seed {state.get('seed')}")
    model.load_state_dict(state['model'])
    del state
    model.eval()
    path = native_path(a.arm)
    sel = ids['measurement'][:a.limit] if a.limit else ids['measurement']
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    arrs, summ = {'row_ids': np.asarray(sel)}, {}
    for R in a.depths:
        t0 = time.time()
        model.eval_mode = dict(steps=int(R))
        if a.cac_tau is not None:
            model.eval_mode['cac_tau'] = float(a.cac_tau)
        per_row, n_tok = [], []
        with torch.inference_mode(), measurement_runtime(a.device), anchor_runtime(a.device):
            for i in range(0, len(sel), a.batch):
                tl = model.token_losses(rows.batch(sel[i:i + a.batch], a.device), path).float()
                tl = tl.reshape(tl.shape[0], -1)
                per_row.append(tl.mean(1).cpu().numpy())
                n_tok.append(np.full(tl.shape[0], tl.shape[1]))
        model.eval_mode = {}
        pr, nt = np.concatenate(per_row), np.concatenate(n_tok)
        arrs[f'nll_r{R}'], arrs[f'ntok_r{R}'] = pr, nt
        summ[str(R)] = float((pr * nt).sum() / nt.sum())
        print('R%-3d NLL %.4f (%d rows, %.0fs)' % (R, summ[str(R)], len(pr), time.time() - t0), flush=True)
        np.savez(out / 'row_nll.npz', **arrs)
        (out / 'row_nll.json').write_text(json.dumps(dict(arm=a.arm, seed=a.seed, cac_tau=a.cac_tau, nll=summ), indent=1) + '\n')
    print('LM_ROW_NLL_DONE', flush=True)


if __name__ == '__main__':
    main()
