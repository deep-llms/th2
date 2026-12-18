"""Mechanism checks on existing DOT checkpoints (docs/DOT_TRANSLATORS_AND_CAPACITY_20261215.md, "Check the proposed
mechanism on existing checkpoints"; user 16 Dec). No training of the model; held-out measurement rows only.

  1. token identity: is the current token recoverable from e (prelude), the core state s_r and the coda input
     h_r = T_out(s_r)? Direct readout (argmax of state . E^T, the tied embedding) versus a linear probe fitted on
     separate rows (top-K frequent tokens).
  2. stability: linear CKA and per-token cosine between depth 1 and depth 2, for the core states s and for the coda
     inputs h (before / after adding the exit anchor a_out), with RMS of s and a_out.
  3. exit context: hold the core state fixed and replace only the exit anchor at sampled positions by the anchor of the
     same token in another row (same-token swap) or of a different token (control); loss change at r = 1 and r = 2.
  (4. gradient agreement across depths with the training truncation: scripts/loop_stationarity.py.)
  python -I scripts/dot_mechanism_checks.py --rows <rows dir> --run <base> <seed> <arm> [--run ...]
L250e: also runs on models without T_out (xA, Bai): h is the coda input (pre-hook); no anchor swap then.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

DEV = 'cuda'  # L250e: --device cpu runs the probes on the node's CPU (no GPU touched)


def amp():
    return torch.autocast('cuda', dtype=torch.bfloat16) if DEV == 'cuda' else torch.autocast('cpu', dtype=torch.bfloat16)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_model(base, seed, arm):
    from efficient_llm.warm_order.loop_screen import config_for, make_model
    state = torch.load(Path(base)/f's{seed}'/arm/'terminal.pt', map_location='cpu', weights_only=False)
    if state['arm'] != arm:
        raise ValueError('checkpoint identity mismatch')
    model = make_model(config_for(arm), arm)
    model.load_state_dict(state['model'])
    model = model.to(DEV).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def cka(a, b):
    a = a.float() - a.float().mean(0)
    b = b.float() - b.float().mean(0)
    return float((a.t() @ b).norm() ** 2 / ((a.t() @ a).norm() * (b.t() @ b).norm()))


def run_depth(m, x, r):
    """hidden() at depth r with _out intercepted: returns (s_r, e, pos, segments, anchors) and the original _out."""
    store, orig = {}, m._out

    def spy(s, e, pos, segments, a=None):
        store.update(s=s, e=e, pos=pos, segments=segments, a=a)
        return orig(s, e, pos, segments, a)
    m._out = spy
    try:
        m.eval_mode = dict(steps=r)
        m.hidden(x, None)
    finally:
        del m._out
    return store


def logits_of(m, h):
    w = m.output_weight() if hasattr(m, 'output_weight') else m.embed.weight
    return F.linear(m.readout_hidden(h), w).float()


def nll(m, h, x):
    lg = logits_of(m, h)[:, :-1]
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction='none').view(x.shape[0], -1)


def has_tout(m):
    return bool(getattr(m, 'final_t', True)) and len(m.translators) >= 2


def coda_input(m, x, r):
    """L250e: the coda's input at depth r for any exit (T_out, none, Bai's e + s), from a pre-hook on the coda block."""
    got = {}
    hook = m.blocks[3].register_forward_pre_hook(lambda mod, a: got.update(h=a[0]))
    try:
        d = run_depth(m, x, r)
    finally:
        hook.remove()
    return d, got['h']


@torch.no_grad()
def collect(m, rows, ids, batch):
    """Per token: e, s1, h1, s2, h2 (h = the coda input), a_out (with a T_out) and the token id."""
    keys = ('e', 's1', 'h1', 's2', 'h2', 'tok') + (('a_out',) if has_tout(m) else ())
    out = {k: [] for k in keys}
    for i in range(0, len(ids), batch):
        x = rows.batch(ids[i:i + batch], DEV)
        with amp():
            (d1, h1), (d2, h2) = coda_input(m, x, 1), coda_input(m, x, 2)
        vals = dict(e=d1['e'], s1=d1['s'], h1=h1, s2=d2['s'], h2=h2, tok=x)
        if has_tout(m):
            vals['a_out'] = d1['a'][-1]
        for k in keys:
            v = vals[k]
            out[k].append(v.reshape(-1, v.shape[-1]).float().cpu() if k != 'tok' else v.reshape(-1).cpu())
    return {k: torch.cat(v) for k, v in out.items()}


PROBE = dict(K=2048, steps=400)  # L250e: --probe_k / --probe_steps (smaller on CPU; same for every model compared)


def probe(fit, ev, key, E, K=None, steps=None):
    """Direct embedding readout vs a linear probe (top-K tokens of the fit rows), accuracy on the eval rows."""
    K, steps = K or PROBE['K'], steps or PROBE['steps']
    top = torch.bincount(fit['tok'], minlength=E.shape[0]).topk(K).indices
    remap = torch.full((E.shape[0],), -1, dtype=torch.long)
    remap[top] = torch.arange(K)
    yf, ye = remap[fit['tok']], remap[ev['tok']]
    Xf, Xe = fit[key][yf >= 0].to(DEV), ev[key][ye >= 0].to(DEV)
    yf, ye = yf[yf >= 0].to(DEV), ye[ye >= 0].to(DEV)
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-5
    W = torch.zeros(Xf.shape[1], K, device=DEV, requires_grad=True)
    b = torch.zeros(K, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=1e-2)
    Zf, Ze = (Xf - mu) / sd, (Xe - mu) / sd
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(Zf @ W + b, yf).backward()
        opt.step()
    with torch.no_grad():
        acc_probe = float(((Ze @ W + b).argmax(-1) == ye).float().mean())
        Ec = E.to(DEV).t()
        direct = torch.cat([(Xe[j:j + 2048] @ Ec).argmax(-1) for j in range(0, len(Xe), 2048)])
        acc_direct = float((direct == top.to(DEV)[ye]).float().mean())
    return dict(direct=round(acc_direct, 4), probe=round(acc_probe, 4), coverage=round(float(len(ye) / len(ev['tok'])), 3))


@torch.no_grad()
def exit_context(m, rows, ids, batch, frac=0.15, seed=0):
    g = torch.Generator().manual_seed(seed)
    acc = {r: dict(none=0., same=0., diff=0., same_pos=0., diff_pos=0., n=0) for r in (1, 2)}
    for i in range(0, len(ids), batch):
        x = rows.batch(ids[i:i + batch], DEV)
        B, T = x.shape
        flat = x.reshape(-1).cpu()
        row = torch.arange(B).repeat_interleave(T)
        cand = torch.nonzero(torch.rand(B * T, generator=g) < frac).view(-1)
        cand = cand[(cand % T) < T - 1]  # the position's own prediction exists
        src_same, src_diff, keep = [], [], []
        for p in cand.tolist():
            same = torch.nonzero((flat == flat[p]) & (row != row[p])).view(-1)
            diff = torch.nonzero((flat != flat[p]) & (row != row[p])).view(-1)
            if len(same) == 0:
                continue
            keep.append(p)
            src_same.append(int(same[torch.randint(len(same), (1,), generator=g)]))
            src_diff.append(int(diff[torch.randint(len(diff), (1,), generator=g)]))
        if not keep:
            continue
        keep_t, ss, sd_ = (torch.tensor(v, device=DEV) for v in (keep, src_same, src_diff))
        for r in (1, 2):
            with amp():
                d = run_depth(m, x, r)
                a_out = d['a'][-1]
                results = {}
                for tag, src in (('none', None), ('same', ss), ('diff', sd_)):
                    a2 = a_out.reshape(B * T, -1).clone()
                    if src is not None:
                        a2[keep_t] = a_out.reshape(B * T, -1)[src]
                    anchors = (*d['a'][:-1], a2.view_as(a_out))
                    h = m._out(d['s'], d['e'], d['pos'], d['segments'], anchors)
                    results[tag] = nll(m, h, x)
            at = torch.zeros(B, T - 1, dtype=torch.bool, device=DEV)
            at.view(-1)[(keep_t // T) * (T - 1) + keep_t % T] = True
            for tag in ('none', 'same', 'diff'):
                acc[r][tag] += float(results[tag].mean())
            acc[r]['same_pos'] += float((results['same'] - results['none'])[at].mean())
            acc[r]['diff_pos'] += float((results['diff'] - results['none'])[at].mean())
            acc[r]['n'] += 1
    out = {}
    for r, v in acc.items():
        n = max(v['n'], 1)
        out[f'r{r}'] = dict(nll=round(v['none'] / n, 4), d_all_same=round((v['same'] - v['none']) / n, 4),
                            d_all_diff=round((v['diff'] - v['none']) / n, 4), d_pos_same=round(v['same_pos'] / n, 4),
                            d_pos_diff=round(v['diff_pos'] / n, 4))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', type=Path, required=True)
    p.add_argument('--run', nargs=3, action='append', required=True, metavar=('BASE', 'SEED', 'ARM'))
    p.add_argument('--fit_rows', type=int, default=64)
    p.add_argument('--eval_rows', type=int, default=32)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--tokens', type=int, default=8192)
    p.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    p.add_argument('--probe_k', type=int, default=2048)
    p.add_argument('--probe_steps', type=int, default=400)
    p.add_argument('--skip_exit_context', action='store_true')
    a = p.parse_args()
    global DEV
    DEV = a.device
    PROBE.update(K=a.probe_k, steps=a.probe_steps)
    from scripts.local_screen import load as load_rows
    rows, ids, _ = load_rows(a.rows)
    meas = ids['measurement']
    fit_ids, ev_ids = meas[:a.fit_rows], meas[a.fit_rows:a.fit_rows + a.eval_rows]
    for base, seed, arm in a.run:
        m = load_model(base, int(seed), arm)
        if m.f.get('layout') != 'pair':
            raise ValueError('pair-layout DOT expected')
        res = dict(arm=arm, seed=int(seed))
        fit, ev = collect(m, rows, fit_ids, a.batch), collect(m, rows, ev_ids, a.batch)
        E = m.embed.weight.detach().float().cpu()
        res['token_identity'] = {k: probe(fit, ev, k, E) for k in ('e', 's1', 'h1', 's2', 'h2')}
        g = torch.Generator().manual_seed(0)
        pick = torch.randperm(len(ev['tok']), generator=g)[:a.tokens]
        S1, S2, H1, H2 = (ev[k][pick].to(DEV) for k in ('s1', 's2', 'h1', 'h2'))
        res['stability'] = dict(cka_s1_s2=round(cka(S1, S2), 4), cka_h1_h2=round(cka(H1, H2), 4),
                                cos_s1_s2=round(float(F.cosine_similarity(S1, S2, -1).mean()), 4),
                                cos_h1_h2=round(float(F.cosine_similarity(H1, H2, -1).mean()), 4),
                                rms_s1=round(float(ev['s1'].pow(2).mean().sqrt()), 4),
                                rms_s2=round(float(ev['s2'].pow(2).mean().sqrt()), 4),
                                rms_h1=round(float(ev['h1'].pow(2).mean().sqrt()), 4),
                                rms_h2=round(float(ev['h2'].pow(2).mean().sqrt()), 4))
        if has_tout(m) and not a.skip_exit_context:  # the anchor swap needs the T_out anchor
            res['stability'].update(rms_a_out=round(float(ev['a_out'].pow(2).mean().sqrt()), 4),
                                    cos_s1_aout=round(float(F.cosine_similarity(ev['s1'], ev['a_out'], -1).mean()), 4))
            res['exit_context'] = exit_context(m, rows, ev_ids, a.batch)
        print(json.dumps(res), flush=True)
        del m
        if DEV == 'cuda':
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
