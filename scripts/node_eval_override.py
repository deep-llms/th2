"""Evaluation-only NLL of a finished fit at given depths, with and without a test-time readout override (L273, 23 Dec).

sct (`tout_tap`, min_depth 2) trains T_out on s_R + s_1 for R >= 2; at R = 1 T_out reads s_1 alone, a scale never seen
in training (the deep sampler draws R = 1 almost never). --tap-min-depth 1 also adds s_1 at R = 1 (T_out reads 2 s_1),
matching the training-time scale. Same weights, same measurement rows; nothing is trained or written next to the run.
  python scripts/node_eval_override.py --rows ROWS --run RUN_DIR --arm ARM --seed S --steps 1 2 --tap-min-depth 1 \
      --device cpu --output OUT.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rows', required=True)
    p.add_argument('--run', required=True, help='finished fit directory holding terminal.pt')
    p.add_argument('--arm', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--steps', type=int, nargs='+', default=[1])
    p.add_argument('--tap-min-depth', type=int, default=1)
    p.add_argument('--extrap', type=float, nargs='*', default=None,
                   help='L276: instead of the tap override, evaluation-only extrapolation s_R + lam (s_R - s_(R-1))')
    p.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    p.add_argument('--limit', type=int, default=None, help='first N measurement rows (default: all)')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    import scripts.loop_screen_study as loop
    from efficient_llm.warm_order.loop_screen import SPECS, config_for, native_path
    from scripts.anchor_long_study import score
    from scripts.local_screen import load
    if a.extrap is None and not (SPECS[a.arm].get('dotrec') or {}).get('tout_tap'):
        raise SystemExit('the arm has no tout_tap (sct) readout')
    rows, ids, _ = load(Path(a.rows))
    meas = ids['measurement'][:a.limit] if a.limit else ids['measurement']
    model = loop.build(config_for(a.arm), a.arm, a.device, a.seed)
    state = torch.load(Path(a.run) / 'terminal.pt', map_location=a.device, weights_only=False)
    if state.get('arm') not in (None, a.arm) or state.get('seed') not in (None, a.seed):
        raise SystemExit(f"checkpoint is {state.get('arm')} seed {state.get('seed')}")
    model.load_state_dict(state['model'])
    del state
    model.passes = SPECS[a.arm].get('passes', 3)
    path = native_path(a.arm)
    base_f = dict(model.f)
    if a.extrap is not None:  # L276: plain evaluation and each extrapolation factor, same rows and weights
        out = dict(arm=a.arm, seed=a.seed, rows=len(meas), device=a.device, extrap=a.extrap, nll={})
        for lam in [None] + list(a.extrap):
            for k in a.steps:
                model.eval_mode = dict(steps=k) if lam is None else dict(steps=k, extrap=lam)
                t0 = time.time()
                v = score(model, rows, meas, {'v': dict(path=path, skip=None)}, a.device)['v']
                key = f'plain_r{k}' if lam is None else f'extrap{lam:g}_r{k}'
                out['nll'][key] = float(v.mean())
                print(key, '%.4f' % v.mean(), '%.0fs' % (time.time() - t0), flush=True)
        model.eval_mode = {}
        Path(a.output).write_text(json.dumps(out, indent=1))
        print('EVAL_OVERRIDE', json.dumps(out['nll']), flush=True)
        return
    out = dict(arm=a.arm, seed=a.seed, rows=len(meas), device=a.device, trained_min_depth=base_f['tout_tap'].get('min_depth', 2),
               override_min_depth=a.tap_min_depth, nll={})
    for label, md in (('as_trained', base_f['tout_tap'].get('min_depth', 2)), ('override', a.tap_min_depth)):
        model.f = dict(base_f, tout_tap=dict(base_f['tout_tap'], min_depth=md))
        for k in a.steps:
            model.eval_mode = dict(steps=k)
            t0 = time.time()
            v = score(model, rows, meas, {'v': dict(path=path, skip=None)}, a.device)['v']
            out['nll'][f'{label}_r{k}'] = float(v.mean())
            print(label, 'r%d' % k, '%.4f' % v.mean(), '%.0fs' % (time.time() - t0), flush=True)
    model.f, model.eval_mode = base_f, {}
    Path(a.output).write_text(json.dumps(out, indent=1))
    print('EVAL_OVERRIDE', json.dumps(out['nll']), flush=True)


if __name__ == '__main__':
    main()
