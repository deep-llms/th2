"""Re-evaluate saved fact-recall checkpoints (scripts/dot_fact_recall.py *.pt) at more depths, without training.

Same facts, same evaluation subset (seeded as in dot_fact_recall.run), same scoring; only the list of depths differs.
  python scripts/dot_fact_depth_eval.py --ckpt <tag>.pt [--ckpt ...] --depths 1 2 4 8 10 12 16 24 32 --out <jsonl>
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import dot_fact_recall as fr  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', type=Path, action='append', required=True)
    p.add_argument('--depths', type=int, nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    import scripts.loop_screen_study as study
    from efficient_llm.warm_order.adaptation_runtime import training_runtime  # noqa: F401 (same imports as training)
    from efficient_llm.warm_order.loop_screen import config_for, native_path
    study.DEVICE = a.device
    for ck in a.ckpt:
        st = torch.load(ck, map_location='cpu', weights_only=False)
        arm, n, seed = st['arm'], int(st['facts']), int(st['seed'])
        torch.manual_seed(seed)
        model = study.build(config_for(arm), arm, a.device, seed)
        model.load_state_dict(st['model'])
        graph = fr.make_graph(seed)
        rng = np.random.default_rng((seed, 7))
        eval_idx = np.sort(rng.choice(n, size=min(n, fr.N_EVAL), replace=False))
        t = lambda z: torch.as_tensor(z, device=a.device)
        sets = {'sr': fr.examples(graph['core'][eval_idx], 'sr'), 'rs': fr.examples(graph['core'][eval_idx], 'rs'),
                'heldout_sr2': fr.examples(graph['core'][eval_idx], 'sr2')}
        res = dict(ckpt=ck.name, arm=arm, facts=n, seed=seed, depths={})
        for r in a.depths:
            row, nll_fact = {}, 0.
            for name, (x, y) in sets.items():
                nll, hit = fr.answer_scores(model, native_path(arm), t(x), t(y), r)
                row[name] = round(float(hit.mean()), 5)
                if name in ('sr', 'rs'):
                    nll_fact = nll_fact + nll / 2
            bits = fr.BITS - nll_fact / math.log(2)
            row['bits_per_param'] = round(float(bits.mean()) * n / fr.unique_params(model), 4)
            res['depths'][f'r{r}'] = row
        with a.out.open('a') as f:
            print(json.dumps(res), file=f, flush=True)
        print(ck.name, {k: (v['sr'], v['heldout_sr2']) for k, v in res['depths'].items()}, flush=True)
        del model


if __name__ == '__main__':
    main()
