"""Depth-extrapolation probes (25 Dec; agreed by the Codex / Gemini / Claude council): evaluation-only per-token NLL of a
finished fit at given loop counts under test-time configurations. No training, no parameter change.

Configurations (comma-free strings):
  base                 the fit as trained
  pi<R>                rotation fits: every learned angle divided by max(1, depth / R)      (position-interpolation analogue)
  yarn<R>_<a>_<b>      rotation fits: NTK-by-parts - planes turning fewer than a full turns over R passes are interpolated,
                       more than b kept, a linear ramp between                                 (YaRN analogue)
  pi<R>@<B> / yarn<R>_<a>_<b>@<B>  the same angles computed for a budget of B passes but run at the given depth
                       (Codex's control L_{8 | A_32}: the change of the map, separated from the extra passes)
  dy<g>                plain fits: Gemini's Depth-YaRN retraction, gamma g, R0 6, channels ranked by |s_6 - s_1| on the
                       calibration rows (slow half interpolated)
  dyi<g>               the same with the channel index as the rank (k / d)
  rdc<a>               plain fits: Gemini's re-centred anchor, alpha a, every 6 passes
  at<c> / atl<c>       plain fits: YaRN-style attention temperature - when R > 6 the core attention logits are scaled by
                       1 + c ln(R / 6) in every pass (at) or only in the passes after 6 (atl)
  cef<eta> / cefre<eta> / cefperm<eta>   plain fits: Codex's causal error feedback - after pass 8 (cef: once; cefre:
                       also after 16 and 24) the loop anchor becomes a0 - eta * scale * sum_{j<i} K_ij g_j, g_j the gradient
                       of position j's next-token loss w.r.t. its own anchor through one core pass + readout (attention
                       keys / values detached, so g_j carries only position j's label), K the causal softmax of the cosine
                       of the pass-8 states (tau 0.1); scale makes |d| = |a0| (eta is a step relative to the anchor);
                       cefperm: the kernel of another row (the same causal structure, unrelated content)
Rows: the calibration rows choose (ranks; the probe prints both sets), the measurement rows report.
  python scripts/node_depthx_probe.py --rows ROWS --run RUN_DIR --arm ARM --seed S --configs base dy0.5 rdc0.1 \
      --steps 4 8 16 32 --sets calibration measurement --device cuda --output OUT_DIR
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_cfg(s, rank):
    m = re.fullmatch(r'(pi|yarn)(\d+)((?:_[0-9.]+){0,2})(?:@(\d+))?', s)
    if s == 'base':
        return {}
    if m:
        kind, R, rest, B = m.group(1), int(m.group(2)), m.group(3), m.group(4)
        vals = [float(v) for v in rest.split('_')[1:]]
        if kind == 'pi':
            if vals:
                raise ValueError(s)
            ev = dict(rot_scale=('pi', R))
        else:
            a_, b_ = (vals + [1., 32.][len(vals):])[:2]
            ev = dict(rot_scale=('yarn', R, a_, b_))
        if B is not None:
            ev['rot_budget'] = int(B)
        return ev
    m = re.fullmatch(r'(dyi|dy)([0-9.]+)', s)
    if m:
        if m.group(1) == 'dy' and rank is None:
            raise ValueError('dy needs the calibration ranks')
        return dict(dyarn=(float(m.group(2)), 6., rank if m.group(1) == 'dy' else 'index'))
    m = re.fullmatch(r'rdc([0-9.]+)', s)
    if m:
        return dict(rdc=(float(m.group(1)), 6))
    m = re.fullmatch(r'(atl|at)(-?[0-9.]+)', s)
    if m:
        return dict(_wrap=(m.group(1), float(m.group(2))))
    m = re.fullmatch(r'(cefre|cefperm|cef)(-?[0-9.]+)', s)
    if m:
        return dict(_wrap=(m.group(1), float(m.group(2))))
    raise ValueError(s)


def install_wrapper(model):
    """Wrap model._recur (an instance attribute shadows the method) for the attention-temperature and CEF probes."""
    import math
    import types
    import torch
    from torch.nn import functional as F
    from efficient_llm.dot_pool.model import Attention, attend
    orig = model._recur
    core = [model.blocks[1], model.blocks[2], *model.core_extra]
    qw = [b.self_attn.q_norm.weight for b in core]
    qw0 = [w.detach().clone() for w in qw]
    attns = [m for m in model.modules() if isinstance(m, Attention)]
    st = dict(t=0, cfg=None, R=None, x=None, a0=None, a_corr=None, s8=None)

    def kvd_forward(self, x, pos, segments):  # keys / values from a detached input: no cross-position gradient
        b, t, _ = x.shape
        c = self.c
        xd = x.detach()
        q = self.q_norm(self.q_proj(x).view(b, t, c.heads, c.head_dim))
        k = self.k_norm(self.k_proj(xd).view(b, t, c.kv_heads, c.head_dim))
        v = self.v_proj(xd).view(b, t, c.kv_heads, c.head_dim)
        angles = pos.float()[..., None] * self.inv
        angles = torch.cat([angles, angles], -1)[:, :, None, :]
        cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)

        def rotary(z):
            return z * cos + torch.cat([-z[..., c.head_dim // 2:], z[..., :c.head_dim // 2]], -1) * sin
        return self.o_proj(attend(rotary(q), rotary(k), v, segments, c.backend))

    def cef_grad(s_in, e, pos, segments, a, args, kw):
        with torch.enable_grad():
            a0r = a[0].detach().clone().requires_grad_(True)
            aa = (a0r, *[None if t_ is None else t_.detach() for t_ in a[1:]])
            for m_ in attns:
                m_.forward = types.MethodType(kvd_forward, m_)
            try:
                y = orig(s_in.detach(), e.detach(), pos, segments, aa, *args, **kw)
                h = model._out(y, e.detach(), pos, segments, aa)
            finally:
                for m_ in attns:
                    del m_.forward
            logits = F.linear(model.readout_hidden(h)[:, :-1], model.embed.weight)
            loss = F.cross_entropy(logits.float().flatten(0, 1), st['x'][:, 1:].flatten(), reduction='sum')
            g, = torch.autograd.grad(loss, a0r)
        return g.float()

    def kernel(s8, perm):
        z = s8.float()
        if perm:
            z = torch.roll(z, 1, 0)  # another row's states: unrelated content, the same causal structure
        z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        sc = torch.einsum('bid,bjd->bij', z, z) / 0.1
        T = sc.shape[-1]
        mask = torch.ones(T, T, dtype=torch.bool, device=sc.device).tril(-1)  # strictly j < i
        sc = sc.masked_fill(~mask, float('-inf'))
        K = torch.softmax(sc, -1)
        return torch.nan_to_num(K, nan=0.)  # row 0 has no valid j

    def wrapped(s, e, pos, segments, a=None, *args, **kw):
        st['t'] += 1
        t, cfg = st['t'], st['cfg']
        if cfg is None:
            return orig(s, e, pos, segments, a, *args, **kw)
        kind, val = cfg
        if kind in ('at', 'atl'):
            R = st['R']
            on = R > 6 and (kind == 'at' or t > 6)
            if not on:
                return orig(s, e, pos, segments, a, *args, **kw)
            fac = 1 + val * math.log(R / 6)
            with torch.no_grad():
                for w, w0 in zip(qw, qw0):
                    w.copy_(w0 * fac)
            try:
                return orig(s, e, pos, segments, a, *args, **kw)
            finally:
                with torch.no_grad():
                    for w, w0 in zip(qw, qw0):
                        w.copy_(w0)
        if t == 1:
            st['a0'] = a[0]
        if st['a_corr'] is not None:
            a = (st['a_corr'], *a[1:])
        y = orig(s, e, pos, segments, a, *args, **kw)
        points = (8, 16, 24) if kind == 'cefre' else (8,)
        if t in points and t < st['R']:
            if t == 8:
                st['s8'] = y.detach()
            g = cef_grad(s, e, pos, segments, a, args, kw)
            d = torch.einsum('bij,bjd->bid', kernel(st['s8'], kind == 'cefperm'), g)
            a0 = st['a0'].float()
            scale = a0.pow(2).mean().sqrt() / d.pow(2).mean().sqrt().clamp_min(1e-12)
            st['a_corr'] = (a0 - val * scale * d).to(st['a0'].dtype)
        return y

    model._recur = wrapped
    return st


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rows', required=True)
    p.add_argument('--run', required=True, help='finished fit directory holding terminal.pt')
    p.add_argument('--arm', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--configs', nargs='+', required=True)
    p.add_argument('--steps', type=int, nargs='+', default=[4, 8, 16, 32])
    p.add_argument('--sets', nargs='+', default=['measurement'], choices=('calibration', 'measurement'))
    p.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    p.add_argument('--threads', type=int, default=12)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    import numpy as np
    import torch
    torch.set_num_threads(a.threads)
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
    path = native_path(a.arm)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    model.eval()
    d = model.c.d
    rot = getattr(model, 'loop_rot_w', None)
    meta = dict(arm=a.arm, seed=a.seed, steps=a.steps, mean_nll={})
    if rot is not None:  # the learned angles: how many full turns each plane makes over 8 passes
        om = getattr(model, 'loop_rot_omega', None)
        th = (rot.detach().float() * om if om is not None else rot.detach().float()).abs().cpu()
        turns8 = th * 8 / (2 * np.pi)
        meta['angles'] = dict(theta_max=float(th.max()), theta_median=float(th.median()),
                              share_turns8_ge1=float((turns8 >= 1).float().mean()),
                              share_turns8_ge0_25=float((turns8 >= .25).float().mean()))
        z = getattr(model, 'loop_rot_z', None)
        if z is not None:
            meta['angles']['decay'] = [float(v) for v in torch.sigmoid(z.detach().float()).cpu()]
        print('ANGLES', json.dumps(meta['angles']), flush=True)
        np.save(out / 'theta.npy', th.numpy())

    wst = install_wrapper(model) if any(re.match(r'(at|cef)', c) for c in a.configs) else None

    def run(ev, sel, keep_states=False):
        ev = dict(ev)
        wcfg = ev.pop('_wrap', None)
        model.eval_mode = ev
        chunks, recs = [], []
        bs = a.batch if wcfg is None or not wcfg[0].startswith('cef') else max(2, a.batch // 2)
        ctx = torch.inference_mode() if wcfg is None or not wcfg[0].startswith('cef') else torch.no_grad()
        with ctx, measurement_runtime(a.device), anchor_runtime(a.device):
            for start in range(0, len(sel), bs):
                tokens = rows.batch(sel[start:start + bs], a.device)
                if wst is not None:
                    wst.update(t=0, cfg=wcfg, R=ev.get('steps'), x=tokens, a0=None, a_corr=None, s8=None)
                chunks.append(model.token_losses(tokens, path).float().cpu().numpy())
                if keep_states:
                    recs.append(model._state_rec)
        model.eval_mode = {}
        arr = np.concatenate(chunks)
        if not np.isfinite(arr).all():
            raise ValueError('nonfinite token losses')
        return arr, recs

    rank = None
    if any(c.startswith('dy') and not c.startswith('dyi') for c in a.configs):
        cal = ids['calibration'][:a.limit] if a.limit else ids['calibration']
        _, recs = run(dict(steps=6, state_rec={1, 6}), cal, keep_states=True)
        pre = model.c.prefix
        num = sum((r[6][:, pre:] - r[1][:, pre:]).abs().sum((0, 1)) for r in recs)
        den = sum(r[6][:, pre:].abs().sum((0, 1)) for r in recs)
        change = (num / den.clamp_min(1e-6)).float()
        order = torch.argsort(change)  # fastest (least change after pass 1) first
        rank = torch.empty(d)
        rank[order] = torch.arange(d, dtype=torch.float32) / (d - 1)
        np.save(out / 'channel_change.npy', change.numpy())
        print('RANKS from %d calibration rows: change median %.3f p10 %.3f p90 %.3f' % (
            len(cal), float(change.median()), float(change.quantile(.1)), float(change.quantile(.9))), flush=True)
    index_rank = torch.arange(d, dtype=torch.float32) / (d - 1)
    for c in a.configs:
        ev0 = parse_cfg(c, rank)
        if ev0.get('dyarn') is not None and isinstance(ev0['dyarn'][2], str):
            ev0['dyarn'] = (*ev0['dyarn'][:2], index_rank)
        for setname in a.sets:
            sel = ids[setname][:a.limit] if a.limit else ids[setname]
            for k in a.steps:
                t0 = time.time()
                arr, _ = run(dict(steps=k, **ev0), sel)
                tag = f'{c}_{setname[:4]}_r{k}'.replace('@', 'at')
                np.save(out / f'nll_{tag}.npy', arr.astype(np.float16))
                meta['mean_nll'][tag] = float(arr.astype(np.float64).mean(-1).mean())
                print(c, setname[:4], 'r%d' % k, '%.4f' % meta['mean_nll'][tag], '%.0fs' % (time.time() - t0), flush=True)
                (out / 'depthx_nll.json').write_text(json.dumps(meta, indent=1))
    print('DEPTHX_DONE', flush=True)


if __name__ == '__main__':
    main()
