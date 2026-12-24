"""Per-token NLL of a finished looped fit at given test depths (24 Dec; the agreed L285 plan's 'depth-benefiting tokens').

The standard evaluation keeps only the per-row mean. This scores every measurement token at each depth and saves a
float16 array [rows, positions] per depth (tokens_nll_r{d}.npy) plus a small JSON. A selector fit (an independent seed)
then picks the tokens with the largest L4 - L32, and every arm is read on that fixed token set.
  python scripts/node_token_nll.py --rows ROWS --run RUN_DIR --arm ARM --seed S --steps 4 8 32 --device cpu \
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
    p.add_argument('--threads', type=int, default=16)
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
    meta = dict(arm=a.arm, seed=a.seed, rows=len(meas), steps=a.steps, mean_nll={})
    model.eval()
    for k in a.steps:
        model.eval_mode = dict(steps=k)
        t0 = time.time()
        chunks = []
        with torch.inference_mode(), measurement_runtime(a.device), anchor_runtime(a.device):
            for start in range(0, len(meas), 4):
                tokens = rows.batch(meas[start:start + 4], a.device)
                chunks.append(model.token_losses(tokens, path).float().cpu().numpy())
        arr = np.concatenate(chunks)
        if not np.isfinite(arr).all():
            raise ValueError('nonfinite token losses')
        np.save(out / f'tokens_nll_r{k}.npy', arr.astype(np.float16))
        meta['mean_nll'][f'r{k}'] = float(arr.astype(np.float64).mean(-1).mean())
        print('r%d' % k, arr.shape, '%.4f' % meta['mean_nll'][f'r{k}'], '%.0fs' % (time.time() - t0), flush=True)
    model.eval_mode = {}
    (out / 'token_nll.json').write_text(json.dumps(meta, indent=1))
    print('TOKEN_NLL_DONE', json.dumps(meta['mean_nll']), flush=True)


if __name__ == '__main__':
    main()
