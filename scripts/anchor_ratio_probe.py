"""How strongly does the we anchor overwrite the recurrent state (user's question, 30 Nov: why the MLP anchor helps at low
r only)? For a trained we-form DOT, at depth r, record at every translator application T(s, e) = norm_out(s + A(e)):
  ratio  = ||A(e)|| / ||s|| per token (the anchor's size against the incoming state),
  cos_s  = cosine(s + A, s)      (how much of the pre-norm sum still points along the state),
  cos_a  = cosine(s + A, A)      (how much points along the anchor).
A ratio far above 1 means each loop boundary mostly resets the state to the anchor. Eval only.

  python scripts/anchor_ratio_probe.py --run <run dir with terminal.pt> --depth 8
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--rows', type=Path, default=Path('/disk/thuat/dot_data_20261126/local_rows'))
    p.add_argument('--depth', type=int, default=8)
    p.add_argument('--n_rows', type=int, default=32)
    a = p.parse_args()
    from scripts.anchor_long_study import score
    from scripts.local_screen import load
    from efficient_llm.warm_order.loop_screen import config_for, make_model, native_path
    arm = a.run.name
    rows, ids, _ = load(a.rows)
    model = make_model(config_for(arm), arm)
    model.load_state_dict(torch.load(a.run/'terminal.pt', map_location='cpu', weights_only=False)['model'])
    model = model.cuda().eval()
    records = []

    def wrap(i, t):
        original = t.forward

        def forward(s, e, code=None, delta=None, anchor=None):
            A = (t.anchor(e) if anchor is None else anchor).float()
            sf = s.float()
            tot = sf + A
            records.append(dict(t=i, ratio=float((A.norm(dim=-1) / sf.norm(dim=-1).clamp_min(1e-6)).mean()),
                                cos_s=float(torch.nn.functional.cosine_similarity(tot, sf, dim=-1).mean()),
                                cos_a=float(torch.nn.functional.cosine_similarity(tot, A, dim=-1).mean())))
            return original(s, e, code=code, delta=delta, anchor=anchor)
        t.forward = forward

    for i, t in enumerate(model.translators):
        if t.form != 'we':
            raise ValueError('the probe is defined for we-form translators')
        wrap(i, t)
    model.eval_mode = dict(steps=a.depth)
    with torch.no_grad():
        nll = float(score(model, rows, ids['calibration'][:a.n_rows], {'v': dict(path=native_path(arm), skip=None)},
                          'cuda')['v'].mean())
    # applications per forward: T0 at each loop boundary (depth times), the coda T last; average over batches
    per = a.depth + 1
    steps = [records[k::per] for k in range(per)]
    out = dict(arm=arm, depth=a.depth, nll=nll, applications=[
        dict(index=k, translator=s[0]['t'], **{m: round(sum(x[m] for x in s) / len(s), 3) for m in ('ratio', 'cos_s', 'cos_a')})
        for k, s in enumerate(steps)])
    print(json.dumps(out, indent=None))


if __name__ == '__main__':
    main()
