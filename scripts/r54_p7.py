"""R54 P7 (council R54: Codex 01 + agy 02): does disagreement between trained block paths of ONE checkpoint rank wrong
tokens better than entropy? Eval only, R52 checkpoints, measurement rows.

A3' (trained M = 9 paths 024 / 204 / 135 / 315): per scored token the distributions p_q of the four paths.
  4-path (agy; 6 + 4 x 3 = 18 core block passes = A0 at M = 18): pbar4, prediction top-1 of pbar4,
        scores JSD4 = H(pbar4) - mean_q H(p_q), H(pbar4), H(p_135)
  2-path (Codex; 135 / 315): pbar2, prediction top-1 of pbar2, scores JSD2, H(p_135), H(pbar2)
A0 (same seed): p at M = 6 / 12 / 18, prediction top-1 of p18; scores H(p18) and DepthJSD(p6, p12, p18) + H(p18).
AURC = mean top-1 error of the retained tokens over coverage 10 %..100 % (91 points, most confident first).
Gate (both councils, the stricter of each, on every seed):
  Codex  AURC(JSD2) lower than AURC(H135) and AURC(Hbar2) (2-path errors) by >= 0.005, 95 % CI over sequences > 0
  agy    AURC(A3' JSD4) lower than AURC(A0 H18) and AURC(A0 DepthJSD + H18) by >= 0.010, CI > 0, and A3' 4-path top-1
         accuracy at full coverage no worse than A0 M = 18 by more than 0.3 points
Otherwise P7 is closed on the LM.

  CUDA_VISIBLE_DEVICES=0 python -u scripts/r54_p7.py --rows ROWS --base BASE --seed S --arm A3P_ARM --a0 A0_ARM --out OUT
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
GRID = np.linspace(.1, 1., 91)


def aurc(score, err):
    """score, err: 1-D tensors on one device; lower score = more confident."""
    idx = torch.argsort(score)
    cum = torch.cumsum(err[idx].float(), 0)
    n = len(err)
    k = torch.clamp((torch.as_tensor(GRID, device=err.device) * n).long(), 1, n)
    return float((cum[k - 1] / k).mean())


def ent(lp):
    return -(lp.exp() * lp).sum(-1)


def load(base, seed, arm):
    from efficient_llm.warm_order.loop_screen import SPECS, config_for, make_model
    from scripts.wca_links import install_wca
    state = torch.load(base / f's{seed}' / arm / 'terminal.pt', map_location='cpu', weights_only=False)
    if state['arm'] != arm:
        raise ValueError('checkpoint identity mismatch')
    model = make_model(config_for(arm), arm)
    model.load_state_dict(state['model'])
    model = model.to('cuda').eval()
    model.passes = SPECS[arm].get('passes', 3)
    if getattr(model, 'wca_kind', None) is None:
        install_wca(model, dict(kind='eval'))
    return model


def logprobs(model, arm, x, R, pth):
    from efficient_llm.warm_order.loop_screen import native_path
    pre = model.c.prefix
    model.eval_mode = dict(steps=R)
    model._wca_eval_path = pth
    try:
        h = model.readout_hidden(model.hidden(x, native_path(arm), skip=None))[:, pre - 1:-1]
        return torch.log_softmax(F.linear(h, model.embed.weight).float(), -1)
    finally:
        model.eval_mode = {}
        model._wca_eval_path = None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', type=Path, required=True)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--arm', required=True, help="A3' arm")
    p.add_argument('--a0', required=True, help='A0 arm (same seed)')
    p.add_argument('--boot', type=int, default=400)
    p.add_argument('--max_rows', type=int, default=0)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    from efficient_llm.warm_order.adaptation_runtime import measurement_runtime
    from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
    from efficient_llm.warm_order.loop_screen import native_path
    from scripts.local_screen import load as load_rows
    rows, ids, _ = load_rows(a.rows)
    meas = ids['measurement'] if not a.max_rows else ids['measurement'][:a.max_rows]
    T = {}

    def add(k, v):
        T.setdefault(k, []).append(v.reshape(-1).cpu())
    with torch.inference_mode(), measurement_runtime('cuda'), anchor_runtime('cuda'):
        model = load(a.base, a.seed, a.arm)
        pre = model.c.prefix
        for i, start in enumerate(range(0, len(meas), 4)):
            x = rows.batch(meas[start:start + 4], 'cuda')
            y = x[:, pre:]
            lp = {q: logprobs(model, a.arm, x, 2, q) for q in ('024', '204', '135', '315')}
            if i == 0:  # the readout matches the trainer's own token losses
                model.eval_mode, model._wca_eval_path = dict(steps=2), '135'
                ref = model.token_losses(x, native_path(a.arm), skip=None).float()
                model.eval_mode, model._wca_eval_path = {}, None
                gap = (ref + lp['135'].gather(-1, y[..., None])[..., 0]).abs().max()
                if gap > 2e-2:
                    raise ValueError(f'readout mismatch {gap:.4f}')
            H = {q: ent(v) for q, v in lp.items()}
            pb4 = torch.stack([v.exp() for v in lp.values()]).mean(0)
            pb2 = .5 * (lp['135'].exp() + lp['315'].exp())
            l4, l2 = torch.log(pb4.clamp_min(1e-30)), torch.log(pb2.clamp_min(1e-30))
            hb4, hb2 = -(pb4 * l4).sum(-1), -(pb2 * l2).sum(-1)
            add('err4', pb4.argmax(-1) != y)
            add('err2', pb2.argmax(-1) != y)
            jsd4 = hb4 - torch.stack(list(H.values())).mean(0)
            add('jsd4', jsd4)
            add('jsd4_h4', jsd4 + hb4)  # agy R54 04: symmetric with A0's DepthJSD + H18
            add('jsd2', hb2 - .5 * (H['135'] + H['315']))
            add('h135', H['135'])
            add('hbar4', hb4)
            add('hbar2', hb2)
            add('nll135', -lp['135'].gather(-1, y[..., None])[..., 0])
            add('nllbar4', -l4.gather(-1, y[..., None])[..., 0])
            add('row', torch.arange(start, start + x.shape[0])[:, None].expand_as(y))
            del lp, pb4, pb2, l4, l2
        del model
        torch.cuda.empty_cache()
        model = load(a.base, a.seed, a.a0)
        for start in range(0, len(meas), 4):
            x = rows.batch(meas[start:start + 4], 'cuda')
            y = x[:, pre:]
            lp = {M: logprobs(model, a.a0, x, R, None) for M, R in (('6', 1), ('12', 2), ('18', 3))}
            H = {M: ent(v) for M, v in lp.items()}
            pbd = torch.stack([v.exp() for v in lp.values()]).mean(0)
            hbd = -(pbd * torch.log(pbd.clamp_min(1e-30))).sum(-1)
            add('a0_err18', lp['18'].argmax(-1) != y)
            add('a0_h18', H['18'])
            add('a0_djsd_h18', hbd - torch.stack(list(H.values())).mean(0) + H['18'])
            add('a0_nll18', -lp['18'].gather(-1, y[..., None])[..., 0])
            del lp, pbd
    T = {k: torch.cat(v).to('cuda') for k, v in T.items()}
    comps = {  # name: (candidate score, candidate errors, baseline score, baseline errors, margin)
        'codex_h135': ('jsd2', 'err2', 'h135', 'err2', .005),
        'codex_hbar2': ('jsd2', 'err2', 'hbar2', 'err2', .005),
        'agy_a0_h18': ('jsd4_h4', 'err4', 'a0_h18', 'a0_err18', .010),
        'agy_a0_djsd': ('jsd4_h4', 'err4', 'a0_djsd_h18', 'a0_err18', .010),
        'info_jsd4h4_vs_hbar4': ('jsd4_h4', 'err4', 'hbar4', 'err4', .0),
        'info_jsd4_vs_hbar4': ('jsd4', 'err4', 'hbar4', 'err4', .0),
        'info_jsd4_vs_h135': ('jsd4', 'err4', 'h135', 'err4', .0),
    }
    res = dict(arm=a.arm, a0=a.a0, seed=a.seed, n_tokens=int(len(T['err4'])), n_rows=int(T['row'].max()) + 1,
               top1_acc=dict(a3p_4path=1 - float(T['err4'].float().mean()), a3p_2path=1 - float(T['err2'].float().mean()),
                             a0_m18=1 - float(T['a0_err18'].float().mean())),
               nll=dict(a3p_135=float(T['nll135'].mean()), a3p_bar4=float(T['nllbar4'].mean()), a0_m18=float(T['a0_nll18'].mean())),
               aurc={}, delta={}, ci95={})
    for nm, (cs, ce, bs, be, _) in comps.items():
        res['aurc'][nm] = dict(cand=aurc(T[cs], T[ce]), base=aurc(T[bs], T[be]))
        res['delta'][nm] = res['aurc'][nm]['base'] - res['aurc'][nm]['cand']
    row, n_rows = T['row'], res['n_rows']
    counts = torch.bincount(row, minlength=n_rows)
    starts = torch.zeros(n_rows + 1, dtype=torch.long, device='cuda')
    starts[1:] = torch.cumsum(counts, 0)
    order = torch.argsort(row, stable=True)
    g = torch.Generator(device='cuda').manual_seed(54)
    boots = {nm: [] for nm in comps}
    for _ in range(a.boot):
        pick = torch.randint(0, n_rows, (n_rows,), device='cuda', generator=g).tolist()
        sel = torch.cat([order[starts[r]:starts[r + 1]] for r in pick])
        for nm, (cs, ce, bs, be, _) in comps.items():
            boots[nm].append(aurc(T[bs][sel], T[be][sel]) - aurc(T[cs][sel], T[ce][sel]))
    for nm, v in boots.items():
        res['ci95'][nm] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    ok = {nm: res['delta'][nm] >= comps[nm][4] and res['ci95'][nm][0] > 0 for nm in comps if not nm.startswith('info')}
    acc_ok = res['top1_acc']['a3p_4path'] >= res['top1_acc']['a0_m18'] - .003
    res['gate'] = dict(codex=ok['codex_h135'] and ok['codex_hbar2'], agy=ok['agy_a0_h18'] and ok['agy_a0_djsd'] and acc_ok,
                       acc_ok=acc_ok, each=ok)
    res['gate']['seed_pass'] = res['gate']['codex'] and res['gate']['agy']
    print(json.dumps(res), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
