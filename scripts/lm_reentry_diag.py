"""Why does a loop trained only to R = m blow up at R = m + 1 on DCLM? (council R13: Codex 01 section 4, Gemini 02
section 2; evaluation only.)

Part A (Gemini): per pass t = 1..T on measurement rows - per-token relative change delta_t = |s_t - s_{t-1}| / |s_{t-1}|
(p10 / p50 / p90 and the share below 0.1), rho_t = rms(s_t) / rms(a0) (the state radius against the T_in anchor), and the
cosine of successive displacements; plus the 'nmatch' control: for t > m the state entering T_in is rescaled per token
to its norm at the input of pass m (NLL at R = m + 1 .. T).
Part A2 (Codex R16): L21 - pass m + 1 with the radius of s_m and the direction of s_{m-1}.
Part B (Codex 2x2): one position i per row (fixed by the seed, independent of the loss). Before pass m + 1 the state at
i comes from s_{m-1} (0) or s_m (1), independently of the prefix < i; one pass, then T_out / coda / head, NLL at i only.
L_00 must equal L_m and L_11 L_{m+1} at those positions (checked). Reports L_10 - L_00 (the token's own re-entry),
L_01 - L_00 (the prefix), the interaction, with row-bootstrap 95% intervals.

  python -m scripts.lm_reentry_diag --rows DIR --run RUN --arm ARM --seed 4 --cap 2 --device cuda --output DIR
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--arm', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--cap', type=int, required=True)
    p.add_argument('--passes', type=int, default=8)
    p.add_argument('--limit', type=int, default=512)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--set', default='measurement', choices=('calibration', 'measurement'))
    p.add_argument('--device', default='cuda')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    import numpy as np
    import torch
    from torch.nn import functional as F
    import scripts.loop_screen_study as loop
    from efficient_llm.warm_order.loop_screen import config_for, native_path
    from scripts.anchor_long_study import anchor_runtime, measurement_runtime
    from scripts.local_screen import load
    rows, ids, _ = load(Path(a.rows))
    model = loop.build(config_for(a.arm), a.arm, a.device, a.seed)
    state = torch.load(Path(a.run) / 'terminal.pt', map_location=a.device, weights_only=False)
    model.load_state_dict(state['model'])
    del state
    model.eval()
    path = native_path(a.arm)
    m = int(a.cap)
    sel = ids[a.set][:a.limit]
    rec = {}
    orig_recur, orig_hidden = model._recur, model.hidden

    def hidden(x, path_=None, **kw):
        rec.update(t=0, states=[], ctx=None)
        return orig_hidden(x, path_, **kw)

    def recur(s, e, pos, segments, a_=None, **kw):
        rec['t'] += 1
        if rec.get('nmatch') and rec['t'] == m:
            rec['norm_m'] = s.float().norm(dim=-1, keepdim=True)
        if rec.get('nmatch') and rec['t'] > m:
            s = (s.float() * rec['norm_m'] / s.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)).to(s.dtype)
        # Codex R16 (the missing cell L21): the input of pass m + 1 keeps its own radius |s_m| but takes the direction of
        # s_{m-1} (the input of pass m), per token; with L11 = L_m, L22 = L_{m+1}, L12 = nmatch it completes radius x direction
        if rec.get('swap') and rec['t'] == m:
            rec['s_prev'] = s
        if rec.get('swap') and rec['t'] == m + 1:
            sp = rec['s_prev'].float()
            s = (sp * s.float().norm(dim=-1, keepdim=True) / sp.norm(dim=-1, keepdim=True).clamp_min(1e-6)).to(s.dtype)
        out = orig_recur(s, e, pos, segments, a_, **kw)
        rec['states'].append((s, out))
        rec['ctx'] = (e, pos, segments, a_, kw)
        return out
    model.hidden, model._recur = hidden, recur
    rng = np.random.default_rng(1000 + a.seed)
    prefix = model.c.prefix
    A = {t: dict(delta=[], rho=[], cos=[]) for t in range(1, a.passes + 1)}
    nll_nm = {R: [0., 0] for R in range(1, a.passes + 1)}
    nll_sw = {R: [0., 0] for R in range(1, a.passes + 1)}
    B = []  # per row: L00, L01, L10, L11, Lm, Lm1
    with torch.inference_mode(), measurement_runtime(a.device), anchor_runtime(a.device):
        for start in range(0, len(sel), a.batch):
            x = rows.batch(sel[start:start + a.batch], a.device)
            # part A: states through `passes` passes
            rec['nmatch'] = False
            model.eval_mode = dict(steps=a.passes)
            model.hidden(x, path)
            e, pos, segments, a0, kw = rec['ctx']
            anc = model.translators[0].anchor(e) if a0 is None else a0[0]
            ra = anc.float().square().mean(-1).sqrt()
            prev_d = None
            for t, (sin, sout) in enumerate(rec['states'], 1):
                d = (sout.float() - sin.float())
                A[t]['delta'].append((d.norm(dim=-1) / sin.float().norm(dim=-1).clamp_min(1e-6)).flatten().cpu())
                A[t]['rho'].append((sout.float().square().mean(-1).sqrt() / ra).flatten().cpu())
                if prev_d is not None:
                    A[t]['cos'].append(F.cosine_similarity(d, prev_d, dim=-1).flatten().cpu())
                prev_d = d
            states = [sin for sin, _ in rec['states']] + [rec['states'][-1][1]]  # s_0 .. s_T
            # nmatch NLL
            rec['nmatch'] = True
            for R in range(m + 1, a.passes + 1):
                model.eval_mode = dict(steps=R)
                tl = model.token_losses(x, path).float()
                nll_nm[R][0] += float(tl.sum()); nll_nm[R][1] += tl.numel()
            rec['nmatch'] = False
            rec['swap'] = True
            for R in range(m + 1, a.passes + 1):
                model.eval_mode = dict(steps=R)
                tl = model.token_losses(x, path).float()
                nll_sw[R][0] += float(tl.sum()); nll_sw[R][1] += tl.numel()
            rec['swap'] = False
            # part B: the 2x2 at pass m + 1 (inputs: s_{m-1} = states[m-1], s_m = states[m])
            s_lo, s_hi = states[m - 1], states[m]
            bsz, L = x.shape
            pos_i = torch.as_tensor(rng.integers(prefix + 8, L - 1, size=bsz), device=x.device)
            idx = torch.arange(L, device=x.device)[None, :]
            for ai, bi in ((0, 0), (0, 1), (1, 0), (1, 1)):
                pre = s_hi if bi else s_lo
                own = s_hi if ai else s_lo
                xin = torch.where((idx == pos_i[:, None])[..., None], own, pre)
                s_out = orig_recur(xin, e, pos, segments, a0, **kw)
                h = model.readout_hidden(model._out(s_out, e, pos, segments, a0))
                hi = h[torch.arange(bsz, device=x.device), pos_i]
                yi = x[torch.arange(bsz, device=x.device), pos_i + 1]
                nll = F.cross_entropy(F.linear(hi, model.embed.weight).float(), yi, reduction='none')
                if (ai, bi) == (0, 0):
                    row = [nll]
                else:
                    row.append(nll)
            for R in (m, m + 1):  # the reference depths at the same positions
                model.eval_mode = dict(steps=R)
                h = model.readout_hidden(model.hidden(x, path))
                hi = h[torch.arange(bsz, device=x.device), pos_i]
                yi = x[torch.arange(bsz, device=x.device), pos_i + 1]
                row.append(F.cross_entropy(F.linear(hi, model.embed.weight).float(), yi, reduction='none'))
            B.append(torch.stack(row, 1).cpu())
    model.eval_mode = {}
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    res = dict(arm=a.arm, cap=m, rows=len(sel), passes={})
    for t, v in A.items():
        dl = torch.cat(v['delta']).numpy()
        rho = torch.cat(v['rho']).numpy()
        row = dict(delta_p10=float(np.quantile(dl, .1)), delta_p50=float(np.quantile(dl, .5)),
                   delta_p90=float(np.quantile(dl, .9)), share_delta_lt_0p1=float((dl < .1).mean()),
                   rho_p50=float(np.quantile(rho, .5)))
        if v['cos']:
            row['cos_p50'] = float(np.quantile(torch.cat(v['cos']).numpy(), .5))
        res['passes'][str(t)] = row
        print('PASS', t, json.dumps({k: round(x_, 4) for k, x_ in row.items()}), flush=True)
    res['nmatch_nll'] = {str(R): v[0] / max(v[1], 1) for R, v in nll_nm.items() if v[1]}
    print('NMATCH', json.dumps({k: round(v, 4) for k, v in res['nmatch_nll'].items()}), flush=True)
    res['swap_nll'] = {str(R): v[0] / max(v[1], 1) for R, v in nll_sw.items() if v[1]}
    print('SWAP_L21', json.dumps({k: round(v, 4) for k, v in res['swap_nll'].items()}), flush=True)
    Bm = torch.cat(B).numpy().astype(np.float64)  # columns L00 L01 L10 L11 Lm Lm1
    boot = np.random.default_rng(7)

    def ci(f):
        vals = [f(Bm[boot.integers(0, len(Bm), len(Bm))]) for _ in range(1000)]
        return [float(f(Bm)), float(np.quantile(vals, .025)), float(np.quantile(vals, .975))]
    res['two_by_two'] = dict(
        check_L00_eq_Lm=float(np.abs(Bm[:, 0] - Bm[:, 4]).max()), check_L11_eq_Lm1=float(np.abs(Bm[:, 3] - Bm[:, 5]).max()),
        L00=float(Bm[:, 0].mean()), L11=float(Bm[:, 3].mean()),
        own=ci(lambda z: (z[:, 2] - z[:, 0]).mean()), prefix=ci(lambda z: (z[:, 1] - z[:, 0]).mean()),
        interaction=ci(lambda z: (z[:, 3] - z[:, 2] - z[:, 1] + z[:, 0]).mean()),
        own_minus_prefix=ci(lambda z: ((z[:, 2] - z[:, 0]) - (z[:, 1] - z[:, 0])).mean()))  # Codex R16: paired difference
    print('TWO_BY_TWO', json.dumps(res['two_by_two']), flush=True)
    (out / 'reentry_diag.json').write_text(json.dumps(res, indent=1) + '\n')
    print('REENTRY_DIAG_DONE', flush=True)


if __name__ == '__main__':
    main()
