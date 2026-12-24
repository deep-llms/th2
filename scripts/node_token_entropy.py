"""Per-token NLL, predictive entropy and top-1 correctness of a finished fit at given depths (25 Dec; the agreed CPU
check (a): is the depth harm on some tokens over-confidence - entropy falls, p_y falls - or a switch of the top guess?).
Saves float16 [rows, positions] arrays nll_r{d}.npy, ent_r{d}.npy and uint8 top1_r{d}.npy, plus token_entropy.json.
The NLL equals model.token_losses on the same rows (checked on the first batch of every depth).
  python scripts/node_token_entropy.py --rows ROWS --run RUN_DIR --arm ARM --seed S --steps 4 8 32 --device cuda \
      --output OUT_DIR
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
    p.add_argument('--steps', type=int, nargs='+', default=[4, 8, 32])
    p.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    p.add_argument('--threads', type=int, default=12)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    import numpy as np
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(a.threads)
    import scripts.loop_screen_study as loop
    from efficient_llm.warm_order.loop_screen import config_for, native_path
    from scripts.anchor_long_study import anchor_runtime, measurement_runtime
    from scripts.local_screen import load
    rows, ids, _ = load(Path(a.rows))
    meas = ids['measurement'][:a.limit] if a.limit else ids['measurement']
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
    pre = model.c.prefix
    meta = dict(arm=a.arm, seed=a.seed, rows=len(meas), steps=a.steps, mean={})
    for k in a.steps:
        model.eval_mode = dict(steps=k)
        t0 = time.time()
        nll_c, ent_c, top_c = [], [], []
        with torch.inference_mode(), measurement_runtime(a.device), anchor_runtime(a.device):
            for start in range(0, len(meas), 4):
                x = rows.batch(meas[start:start + 4], a.device)
                h = model.readout_hidden(model.hidden(x, path))[:, pre - 1:-1]
                y = x[:, pre:]
                hh, yy = h.reshape(-1, model.c.d), y.reshape(-1)
                nl, en, tp = [], [], []
                for s0 in range(0, len(yy), 1024):
                    lp = F.log_softmax(F.linear(hh[s0:s0 + 1024], model.embed.weight).float(), -1)
                    nl.append(-lp.gather(-1, yy[s0:s0 + 1024, None])[:, 0])
                    en.append(-(lp.exp() * lp).sum(-1))
                    tp.append(lp.argmax(-1) == yy[s0:s0 + 1024])
                nll = torch.cat(nl).reshape_as(y)
                if start == 0:
                    ref = model.token_losses(x, path).float()
                    if not torch.allclose(nll, ref, atol=2e-3, rtol=1e-3):
                        raise ValueError('NLL differs from token_losses: %.5f' % float((nll - ref).abs().max()))
                nll_c.append(nll.cpu().numpy())
                ent_c.append(torch.cat(en).reshape_as(y).cpu().numpy())
                top_c.append(torch.cat(tp).reshape_as(y).cpu().numpy())
        nll_a, ent_a, top_a = np.concatenate(nll_c), np.concatenate(ent_c), np.concatenate(top_c)
        if not (np.isfinite(nll_a).all() and np.isfinite(ent_a).all()):
            raise ValueError('nonfinite values')
        np.save(out / f'nll_r{k}.npy', nll_a.astype(np.float16))
        np.save(out / f'ent_r{k}.npy', ent_a.astype(np.float16))
        np.save(out / f'top1_r{k}.npy', top_a.astype(np.uint8))
        meta['mean'][f'r{k}'] = dict(nll=float(nll_a.astype(np.float64).mean()), ent=float(ent_a.astype(np.float64).mean()),
                                     top1=float(top_a.mean()))
        print('r%d' % k, json.dumps(meta['mean'][f'r{k}']), '%.0fs' % (time.time() - t0), flush=True)
    model.eval_mode = {}
    (out / 'token_entropy.json').write_text(json.dumps(meta, indent=1))
    print('TOKEN_ENTROPY_DONE', flush=True)


if __name__ == '__main__':
    main()
