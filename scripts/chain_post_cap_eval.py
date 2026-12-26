"""Evaluation-only post-cap stabilisers on a finished chain pilot (council R12, 26 Dec). No training, same checkpoint.

The chain8 cap-4 DOT solves k 1-7 at R4 but collapses past its cap (R16 53.6%, R32 19.3% on average). Each scheme
changes only passes t > m = the training cap (or t >= 2 where stated) at test time:
  base         the plain recurrence
  vmean        Codex R12: in every core attention block, for t > m, out' = attend(q, k, v_t) - cummean_prefix(v_t - v_m)
               (the common shift of the values since pass m is removed with the uniform causal weights; differences
               between values still enter the read)
  vhold        Codex's control: attend(q_t, k_t, v_m) (all values held at pass m, new queries / keys)
  sdc<d0>      Gemini E1: for t >= 2, s_t = (1 - w) s_{t-1} + w s~_t, w = delta^2 / (delta^2 + d0^2),
               delta = |s~_t - s_{t-1}| / |s_{t-1}| per token
  sdcm<d0>     the same gate only for t > m (in-cap passes unchanged)
  proj         Codex R13: past the cap, remove from the pass input the per-token direction of a self-attention-only pass
  projlen      its control: the same displacement length, the old direction
  khold[m]     RAM-DOT phase 1: core keys held from pass m (default the cap), values / queries evolve; kvhold[m] holds both
  hfz<thr>     prior control (2510.14961): one-way hard freeze per token once the relative change < thr (from pass 2)
  hgate<d0>    hard reversible gate: take the new state only where the relative change > d0
  rmc          Gemini E2 (eval-only version on a plain checkpoint): for t > m, s_t = (1 - b) s_{t-1} + b s~_t,
               b = max(0.2, (m / t)^(2/3))
  rmcrev       Codex's control: the same b values over passes m+1..R in reverse order (same sum and sum of squares)
Reports top-1 accuracy and the share of predictions among the four chain ends per k and R (pilot.measure).

  python -m scripts.chain_post_cap_eval --run DIR --chain-len 8 --queries 8 --cap 4 --device cuda --output DIR
"""
import argparse
import json
import math
from pathlib import Path

import torch


def install(model, st):
    """Pass counter (st['t']) through _recur; scheme hooks on the recurrence and the core attention blocks."""
    orig_recur = model._recur
    orig_hidden = model.hidden

    def hidden(x, path=None, **kw):
        st['t'], st['vm'], st['frozen'], st['v'], st['P'], st['prev_in'] = 0, {}, None, None, None, None
        st['km'], st['vk'] = {}, {}
        model._cac_tau_tok = None
        return orig_hidden(x, path, **kw)

    def recur(s, e, pos, segments, a=None, **kw):
        st['t'] += 1
        t, m, cfg = st['t'], st['m'], st['cfg']
        if st.get('dac') is not None and t >= 2:
            # R20 DAC-DOT (Gemini 02; Codex 04): passes <= m keep tau = 1; past the cap, the anchor is cooled only for tokens
            # still moving: delta = |s_{t-1} - s_{t-2}| / |s_{t-2}| (the last pass's relative change), a = d^2 / (d^2 + d*^2),
            # tau = 1 - a (1 - max(0.35, sqrt(m / t))); 'dacg': the same passes with one global tau per pass (calibration means)
            tok = torch.ones(s.shape[:-1], device=s.device, dtype=torch.float32)
            if t > m and st.get('dacg') is not None:
                tok = tok * float(st['dacg'].get(t, 1.))
            elif t > m and st['prev_in'] is not None:
                prev = st['prev_in'].float()
                dl = (s.float() - prev).norm(dim=-1) / (prev.norm(dim=-1) + 1e-6)
                aa = dl.square() / (dl.square() + float(st['dac']) ** 2)
                tok = 1 - aa * (1 - max(.35, math.sqrt(m / t)))
                rec = st.setdefault('dac_rec', {}).setdefault(t, [0., 0])
                rec[0] += float(tok.sum()); rec[1] += tok.numel()
            model._cac_tau_tok = tok
        st['prev_in'] = s.detach()
        if cfg in ('proj', 'projlen'):
            # Codex R13: v = the input of the last trained pass (s_{m-1}); at the first pass past the cap, b = G_e(v), one pass
            # with self-only attention in every core block; u = (b - v) / |b - v| per token; past the cap the pass input is
            # x = v + (I - u u^T)(s - v) ('proj'), or the length-matched control x = v + |(I - P) d| d / |d| ('projlen')
            if t == m:
                st['v'] = s.detach()
            if t > m:
                if st['P'] is None:
                    st['selfonly'] = True
                    try:
                        b = orig_recur(st['v'], e, pos, segments, a, **kw)
                    finally:
                        st['selfonly'] = False
                    dv = (b.float() - st['v'].float())
                    st['P'] = dv / dv.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                v, u = st['v'].float(), st['P']
                d = s.float() - v
                dperp = d - (d * u).sum(-1, keepdim=True) * u
                if cfg == 'proj':
                    s = (v + dperp).to(s.dtype)
                else:
                    dn = d.norm(dim=-1, keepdim=True)
                    s = torch.where(dn > 0, v + dperp.norm(dim=-1, keepdim=True) * d / dn.clamp_min(1e-12), v).to(s.dtype)
        out = orig_recur(s, e, pos, segments, a, **kw)
        if (cfg.startswith('sdcm') and t > m) or (cfg.startswith('sdc') and not cfg.startswith('sdcm') and t >= 2):
            d0 = float(cfg[4:] if cfg.startswith('sdcm') else cfg[3:])  # sdcm<d0>: the same gate only past the cap
            delta = (out.float() - s.float()).norm(dim=-1, keepdim=True) / (s.float().norm(dim=-1, keepdim=True) + 1e-6)
            w = delta.square() / (delta.square() + d0 * d0)
            out = ((1 - w) * s.float() + w * out.float()).to(out.dtype)
        elif (cfg.startswith('hfzm') and t > m) or (cfg.startswith('hfz') and not cfg.startswith('hfzm') and t >= 2):
            # prior control (Geiping, Yang & Su 2510.14961): a token freezes for good once its relative change falls below
            # the threshold (one-way, hard; the same signal as sdc)
            thr = float(cfg[4:] if cfg.startswith('hfzm') else cfg[3:])  # hfzm<thr>: only past the cap (Gemini R13)
            delta = (out.float() - s.float()).norm(dim=-1) / (s.float().norm(dim=-1) + 1e-6)
            fz = st['frozen'] if st['frozen'] is not None else torch.zeros_like(delta, dtype=torch.bool)
            fz = fz | (delta < thr)
            st['frozen'] = fz
            out = torch.where(fz[..., None], s, out)
        elif cfg.startswith('hgate') and t >= 2:  # a hard, reversible on / off gate on the same signal (no softness)
            d0 = float(cfg[5:])
            delta = (out.float() - s.float()).norm(dim=-1, keepdim=True) / (s.float().norm(dim=-1, keepdim=True) + 1e-6)
            out = torch.where(delta > d0, out, s)
        elif cfg in ('rmc', 'rmcrev') and t > m:
            R = int(model.eval_mode.get('steps', t))
            tt = t if cfg == 'rmc' else m + 1 + R - t  # Codex R12 control: the same steps in reverse order over m+1..R
            b = max(.2, (m / tt) ** (2 / 3))
            out = ((1 - b) * s.float() + b * out.float()).to(out.dtype)
        return out
    model.hidden, model._recur = hidden, recur

    from efficient_llm.dot_pool.model import attend
    core = [model.blocks[1], model.blocks[2], *getattr(model, 'core_extra', ())]
    for bi, blk in enumerate(core):
        base = blk.self_attn

        def fwd(x, pos, segments, _base=base, _bi=bi):
            c = _base.c
            b, T, _ = x.shape
            q = _base.q_norm(_base.q_proj(x).view(b, T, c.heads, c.head_dim))
            k = _base.k_norm(_base.k_proj(x).view(b, T, c.kv_heads, c.head_dim))
            v = _base.v_proj(x).view(b, T, c.kv_heads, c.head_dim)
            ang = pos.float()[..., None] * _base.inv
            ang = torch.cat([ang, ang], -1)[:, :, None, :]
            cos, sin = ang.cos().to(q.dtype), ang.sin().to(q.dtype)

            def rot(z):
                return z * cos + torch.cat([-z[..., c.head_dim // 2:], z[..., :c.head_dim // 2]], -1) * sin
            q, k = rot(q), rot(k)
            t, m, cfg = st['t'], st['m'], st['cfg']
            if st.get('selfonly'):  # Codex R13: every token attends only to itself (softmax of one key = its own value)
                if c.kv_heads != c.heads:
                    v = v.repeat_interleave(c.heads // c.kv_heads, dim=2)
                return _base.o_proj(v.reshape(b, T, -1))
            if cfg in ('vmean', 'vhold') and t == m:
                st['vm'][_bi] = v.detach()
            if cfg == 'vhold' and t > m:
                return _base.o_proj(attend(q, k, st['vm'][_bi], segments, c.backend))
            if cfg.startswith(('khold', 'kvhold')):
                # RAM-DOT phase 1 (docs/DOT_STATIONARY_KEYS_DYNAMIC_VALUES_20261226.md): the post-norm, post-RoPE keys of
                # every core block are held from pass mK (khold: the training cap; khold1 / khold2: pass 1 / 2) while
                # queries and values keep evolving; kvhold holds the values too (the KV-sharing / ROM control)
                tail = cfg[6:] if cfg.startswith('kvhold') else cfg[5:]
                mk = int(tail) if tail else m
                if t == mk:
                    st['km'][_bi] = k.detach()
                    st['vk'][_bi] = v.detach()
                if t > mk:
                    k = st['km'][_bi]
                    if cfg.startswith('kvhold'):
                        v = st['vk'][_bi]
            out = attend(q, k, v, segments, c.backend)
            if cfg == 'vmean' and t > m:
                if segments is not None:
                    raise NotImplementedError('vmean: single-document rows only')
                dv = (v - st['vm'][_bi]).float()
                cm = dv.cumsum(1) / torch.arange(1, T + 1, device=x.device, dtype=torch.float32)[None, :, None, None]
                if c.kv_heads != c.heads:
                    cm = cm.repeat_interleave(c.heads // c.kv_heads, dim=2)
                out = (out.float() - cm.reshape(b, T, -1)).to(out.dtype)
            return _base.o_proj(out)
        base.forward = fwd


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--arm-name', default='chain24_dot', help='the pilot spec of the checkpoint (chain24_async, chain24_grr, ...)')
    p.add_argument('--chain-len', type=int, default=8)
    p.add_argument('--queries', type=int, default=8)
    p.add_argument('--cap', type=int, default=4)
    p.add_argument('--configs', nargs='+', default=['base', 'vmean', 'vhold', 'sdc0.25', 'sdc0.15', 'sdc0.35', 'rmc', 'rmcrev'])
    p.add_argument('--depths', type=int, nargs='+', default=[1, 2, 4, 8, 12, 16, 24, 32])
    p.add_argument('--rows', type=int, default=2048)
    p.add_argument('--device', default='cuda')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    import scripts.dot_chain_pilot as cp
    from efficient_llm.warm_order.loop_screen import make_model
    cp.QUERIES, cp.CHAIN_LEN = a.queries, a.chain_len
    model = make_model(cp.config(), a.arm_name).to(a.device)
    state = torch.load(Path(a.run) / 'terminal.pt', map_location=a.device, weights_only=False)
    model.load_state_dict(state['model'])
    st = dict(t=0, m=int(a.cap), cfg='base', vm={})
    install(model, st)
    sets = {'measurement': cp.eval_sets(a.rows)['measurement']}
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for cfg in a.configs:
        parts = cfg.split('+')  # e.g. dac0.15+hfzm0.15: DAC with the past-cap hard freeze
        dac = [x for x in parts if x.startswith('dac')]
        taus = [x for x in parts if x.startswith('tau')]
        rest = [x for x in parts if not x.startswith(('dac', 'tau'))]
        st['cfg'] = rest[0] if rest else (taus[0] if taus else 'base')
        st['dac'], st['dacg'] = None, None
        if dac:
            st['dac'] = float(dac[0][4:] if dac[0].startswith('dacg') else dac[0][3:])
            if dac[0].startswith('dacg'):  # Codex R20: the global per-pass schedule with DAC's mean tau (calibration rows)
                st['dac_rec'] = {}
                cp.measure(model, a.arm_name, {'calibration': cp.eval_sets(min(a.rows, 512))['calibration']},
                           tuple(a.depths), a.device)
                st['dacg'] = {t: v[0] / max(v[1], 1) for t, v in st['dac_rec'].items()}
                print('DACG_MEANS', json.dumps({k: round(v, 3) for k, v in sorted(st['dacg'].items())}), flush=True)
        if taus:  # Codex R14: a fixed test-time tau at every pass >= 2 (needs a cac model); tau1+hfzm0.15 combines
            model.eval_mode['cac_tau'] = float(taus[0][3:])
        r = cp.measure(model, a.arm_name, sets, tuple(a.depths), a.device)
        model.eval_mode.pop('cac_tau', None)
        st['dac'], st['dacg'] = None, None
        res[cfg] = r
        for R in a.depths:
            acc = r['measurement'][str(R)]
            mean = sum(acc.values()) / len(acc)
            print('%-8s R%-3d mean %.3f | ' % (cfg, R, mean) + ' '.join('k%s %.3f' % (k, v) for k, v in acc.items()),
                  '| in4 %.3f' % (sum(r['measurement_in4'][str(R)].values()) / len(acc)), flush=True)
    (out / 'post_cap.json').write_text(json.dumps(res, indent=1) + '\n')
    print('POST_CAP_DONE', flush=True)


if __name__ == '__main__':
    main()
