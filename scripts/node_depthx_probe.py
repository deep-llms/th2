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
    raise ValueError(s)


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

    def run(ev, sel, keep_states=False):
        model.eval_mode = ev
        chunks, recs = [], []
        with torch.inference_mode(), measurement_runtime(a.device), anchor_runtime(a.device):
            for start in range(0, len(sel), a.batch):
                tokens = rows.batch(sel[start:start + a.batch], a.device)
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
