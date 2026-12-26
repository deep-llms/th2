"""Evaluation-only post-cap stabilisers on an LM checkpoint (council R13): the recurrence hooks of
scripts/chain_post_cap_eval.py (sdc<d0> from pass 2, sdcm<d0> past the cap, rmc) on DCLM measurement rows, mean NLL
per depth. For a fit trained only up to `--cap` loops (r2fix: always 2; DOT-Cap2: 1 / 2) that collapses past its cap.

  python -m scripts.lm_post_cap_eval --rows DIR --run RUN --arm ARM --seed 4 --cap 2 --device cuda --output DIR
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
    p.add_argument('--cap', type=int, required=True)
    p.add_argument('--configs', nargs='+', default=['base', 'sdcm0.25', 'sdcm0.15', 'sdc0.25', 'rmc'])
    p.add_argument('--depths', type=int, nargs='+', default=[1, 2, 3, 4, 6, 8, 16])
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--device', default='cuda')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    import torch
    import scripts.loop_screen_study as loop
    from efficient_llm.warm_order.loop_screen import config_for, native_path
    from scripts.anchor_long_study import anchor_runtime, measurement_runtime
    from scripts.local_screen import load
    from scripts.chain_post_cap_eval import install
    rows, ids, _ = load(Path(a.rows))
    model = loop.build(config_for(a.arm), a.arm, a.device, a.seed)
    state = torch.load(Path(a.run) / 'terminal.pt', map_location=a.device, weights_only=False)
    if state.get('arm') not in (None, a.arm) or state.get('seed') not in (None, a.seed):
        raise SystemExit(f"checkpoint is {state.get('arm')} seed {state.get('seed')}")
    model.load_state_dict(state['model'])
    del state
    model.eval()
    st = dict(t=0, m=int(a.cap), cfg='base', vm={})
    install(model, st)
    path = native_path(a.arm)
    sel = ids['measurement'][:a.limit] if a.limit else ids['measurement']
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for cfg in a.configs:
        # 'tau<x>+<hook>' (R16): a fixed test tau together with a recurrence hook such as hfzm0.1
        tau_part, hook = (cfg.split('+', 1) if '+' in cfg else (cfg, cfg))
        st['cfg'] = hook if tau_part.startswith('tau') and '+' in cfg else cfg
        res[cfg] = {}
        for R in a.depths:
            t0 = time.time()
            model.eval_mode = dict(steps=int(R))
            if tau_part.startswith('tau'):  # R09 / R14 control for D2: a fixed test-time tau at every pass >= 2
                model.eval_mode['cac_tau'] = float(tau_part[3:])
            tot, n = 0., 0
            with torch.inference_mode(), measurement_runtime(a.device), anchor_runtime(a.device):
                for i in range(0, len(sel), a.batch):
                    tl = model.token_losses(rows.batch(sel[i:i + a.batch], a.device), path).float()
                    tot += float(tl.sum())
                    n += tl.numel()
            model.eval_mode = {}
            res[cfg][str(R)] = tot / n
            print('%-9s R%-3d NLL %.4f (%.0fs)' % (cfg, R, tot / n, time.time() - t0), flush=True)
            (out / 'lm_post_cap.json').write_text(json.dumps(res, indent=1) + '\n')
    print('LM_POST_CAP_DONE', flush=True)


if __name__ == '__main__':
    main()
