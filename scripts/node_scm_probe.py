"""SCM step 0 (25 Dec; agreed by the Codex / Gemini / Claude council): measurements on a finished PLAIN fit, CPU only.

--mode record: the plain trajectory (g = 0, values unchanged) to --depth loops; at every pass t >= 3 and every scored
  token the secant gain lam = <u, v> / |u|^2 (clipped to +-0.75), its fit c = cos^2(u, v) and the potential momentum
  m = c lam / (1 + sqrt(1 - lam))^2 (dot_recurrent.hidden 'scm'). Writes per-t statistics (scm_stats.json: share of
  lam < 0, share clipped, mean lam / c / m, median / p90 / p99 of |m|), lam / c arrays [rows, scored positions] float16
  for the kept passes (scm_lam_c.npz) and the plain per-token NLL at --depth (nll_off_r{depth}.npy).
--mode nll: per-token NLL with UNTRAINED SCM at fixed g (and the ablation rules) at --steps loops.
  Config strings: g0.5 | g0.5:noconf | g0.5:abs | g0.5:aitken (abs = |mu|, aitken = c lam / (1 - lam)); on an SCM
  fit gL = its learned g (gL:noconf, gL:abs, gL:aitken; g0 = momentum off on the same weights).
  python scripts/node_scm_probe.py --rows ROWS --run RUN_DIR --arm ARM --seed S --mode nll --configs g0.25 g0.5 \
      --steps 4 8 32 --device cpu --output OUT_DIR
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
KEEP_T = (3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32)


def parse_cfg(s):
    parts = s.split(':')
    if not parts[0].startswith('g'):
        raise ValueError(s)
    ev = {} if parts[0] == 'gL' else dict(scm_g=float(parts[0][1:]))  # gL: the learned g of an SCM fit
    for p_ in parts[1:]:
        if p_ == 'noconf':
            ev['scm_noconf'] = True
        elif p_ in ('abs', 'aitken'):
            ev['scm_rule'] = p_
        else:
            raise ValueError(s)
    return ev


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rows', required=True)
    p.add_argument('--run', required=True, help='finished fit directory holding terminal.pt')
    p.add_argument('--arm', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--mode', required=True, choices=('record', 'nll'))
    p.add_argument('--depth', type=int, default=32)
    p.add_argument('--configs', nargs='*', default=[])
    p.add_argument('--steps', type=int, nargs='+', default=[4, 8, 32])
    p.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    p.add_argument('--threads', type=int, default=12)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    import numpy as np
    import torch
    torch.set_num_threads(a.threads)
    import scripts.loop_screen_study as loop
    from efficient_llm.warm_order.loop_screen import config_for, native_path
    from scripts.anchor_long_study import anchor_runtime, measurement_runtime
    from scripts.local_screen import load
    cfgs = [(c, parse_cfg(c)) for c in a.configs]
    if a.mode == 'nll' and not cfgs:
        raise SystemExit('--mode nll needs --configs')
    rows, ids, _ = load(Path(a.rows))
    meas = ids['measurement'][:a.limit] if a.limit else ids['measurement']
    model = loop.build(config_for(a.arm), a.arm, a.device, a.seed)
    state = torch.load(Path(a.run) / 'terminal.pt', map_location=a.device, weights_only=False)
    if state.get('arm') not in (None, a.arm) or state.get('seed') not in (None, a.seed):
        raise SystemExit(f"checkpoint is {state.get('arm')} seed {state.get('seed')}")
    model.load_state_dict(state['model'])
    del state
    if model.f.get('scm') is not None and a.mode == 'record':
        raise SystemExit('record mode reads a plain fit')
    if model.f.get('scm') is None and any(c == 'gL' or c.startswith('gL:') for c in a.configs):
        raise SystemExit('gL (learned g) needs an SCM fit')
    if model.f.get('scm') is not None:
        print('learned g = tanh(theta) = %.4f' % float(torch.tanh(model.scm_theta.detach())), flush=True)
    path = native_path(a.arm)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    model.eval()
    pre = model.c.prefix

    def run(ev, record=False):
        model.eval_mode = ev
        chunks, recs = [], {}
        with torch.inference_mode(), measurement_runtime(a.device), anchor_runtime(a.device):
            for start in range(0, len(meas), 4):
                tokens = rows.batch(meas[start:start + 4], a.device)
                chunks.append(model.token_losses(tokens, path).float().cpu().numpy())
                if record:
                    for t, lam, c in model._scm_rec:
                        recs.setdefault(t, []).append((lam[:, pre - 1:-1].numpy(), c[:, pre - 1:-1].numpy()))
        model.eval_mode = {}
        arr = np.concatenate(chunks)
        if not np.isfinite(arr).all():
            raise ValueError('nonfinite token losses')
        if record:
            recs = {t: (np.concatenate([x for x, _ in v]), np.concatenate([y for _, y in v])) for t, v in recs.items()}
        return arr, recs

    if a.mode == 'record':
        t0 = time.time()
        arr, recs = run(dict(steps=a.depth, scm_g=0., scm_record=True), record=True)
        if arr.shape != recs[3][0].shape:
            raise ValueError(f'alignment: nll {arr.shape} vs lam {recs[3][0].shape}')
        np.save(out / f'nll_off_r{a.depth}.npy', arr.astype(np.float16))
        stats = {}
        for t in sorted(recs):
            lam, c = (x.astype(np.float64) for x in recs[t])
            m = c * lam / (1 + np.sqrt(1 - lam)) ** 2
            am = np.abs(m)
            stats[t] = dict(lam_neg=float((lam < 0).mean()), lam_clip=float((np.abs(lam) >= .7499).mean()),
                            lam_mean=float(lam.mean()), lam_median=float(np.median(lam)), c_mean=float(c.mean()),
                            m_mean=float(m.mean()), m_neg=float((m < 0).mean()), absm_median=float(np.median(am)),
                            absm_p90=float(np.quantile(am, .9)), absm_p99=float(np.quantile(am, .99)))
        keep = {f'{k}_t{t}': recs[t][j].astype(np.float16) for t in KEEP_T if t in recs for j, k in ((0, 'lam'), (1, 'c'))}
        np.savez(out / 'scm_lam_c.npz', **keep)
        meta = dict(arm=a.arm, seed=a.seed, rows=len(meas), depth=a.depth, plain_nll=float(arr.astype(np.float64).mean()),
                    stats=stats, seconds=round(time.time() - t0))
        (out / 'scm_stats.json').write_text(json.dumps(meta, indent=1))
        for t in (3, 4, 5, 6, 8, 12, 16, 32):
            if t in stats:
                s = stats[t]
                print('t%-2d lam<0 %.3f  lam med %+.3f  c %.3f  |m| med %.4f p90 %.4f  m<0 %.3f' % (
                    t, s['lam_neg'], s['lam_median'], s['c_mean'], s['absm_median'], s['absm_p90'], s['m_neg']), flush=True)
        print('SCM_RECORD_DONE plain r%d %.4f %ds' % (a.depth, meta['plain_nll'], meta['seconds']), flush=True)
        return
    meta = dict(arm=a.arm, seed=a.seed, rows=len(meas), steps=a.steps, mean_nll={})
    for name, ev in cfgs:
        for k in a.steps:
            t0 = time.time()
            arr, _ = run(dict(steps=k, **ev))
            tag = name.replace(':', '_')
            np.save(out / f'nll_{tag}_r{k}.npy', arr.astype(np.float16))
            meta['mean_nll'][f'{tag}_r{k}'] = float(arr.astype(np.float64).mean(-1).mean())
            print(name, 'r%d' % k, '%.4f' % meta['mean_nll'][f'{tag}_r{k}'], '%.0fs' % (time.time() - t0), flush=True)
            (out / 'scm_nll.json').write_text(json.dumps(meta, indent=1))
    print('SCM_NLL_DONE', json.dumps(meta['mean_nll']), flush=True)


if __name__ == '__main__':
    main()
