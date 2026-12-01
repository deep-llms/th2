"""Why does the MLP anchor help at low r only (user, 30 Nov)? Post hoc on a trained we-form DOT with an MLP anchor:
replace each translator's anchor MLP(n(e)) by its best linear fit W n(e) (+ b) on calibration tokens, and by zero,
and score the calibration rows at several depths r. If the recurrent core rebuilds the anchor's nonlinear features as r
grows, the NLL cost of linearizing the anchor is large at r = 1 and shrinks with r. No retraining; the original anchors
are restored after every case.

  python scripts/anchor_linearize_probe.py --run /disk/thuat/dot_runs_local/l1_20261126/s0/dotpair_rand_inj_mlp4096_si_coda_we_lr14_4x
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


class Affine(torch.nn.Module):
    def __init__(self, w, b):
        super().__init__()
        self.w, self.b = torch.nn.Parameter(w, requires_grad=False), torch.nn.Parameter(b, requires_grad=False)

    def forward(self, x):
        return x @ self.w + self.b


class Zero(torch.nn.Module):
    def forward(self, x):
        return torch.zeros_like(x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True, help='a run dir with terminal.pt (arm from its name)')
    p.add_argument('--rows', type=Path, default=Path('/disk/thuat/dot_data_20261126/local_rows'))
    p.add_argument('--depths', nargs='+', type=int, default=[1, 2, 3, 4, 8])
    p.add_argument('--fit_rows', type=int, default=128, help='calibration rows used to fit the linear map')
    a = p.parse_args()
    from scripts.anchor_long_study import score
    from scripts.local_screen import load
    from efficient_llm.warm_order.loop_screen import config_for, make_model, native_path
    arm = a.run.name
    rows, ids, _ = load(a.rows)
    model = make_model(config_for(arm), arm)
    state = torch.load(a.run/'terminal.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'])
    model = model.cuda().eval()
    cal, path = ids['calibration'], native_path(arm)
    ts = list(model.translators)
    if any(t.form != 'we' for t in ts):
        raise ValueError('the probe is defined for we-form translators')

    def nll(r):
        model.eval_mode = dict(steps=r)
        try:
            return float(score(model, rows, cal, {'v': dict(path=path, skip=None)}, 'cuda')['v'].mean())
        finally:
            model.eval_mode = {}

    # fit: capture each anchor MLP's input n(e) and output on fit_rows calibration rows (e does not depend on r)
    seen = {i: ([], []) for i in range(len(ts))}

    def capture(i):
        def hook(module, inp, out):  # returns None, so the output is left unchanged
            seen[i][0].append(inp[0].detach().float().flatten(0, -2))
            seen[i][1].append(out.detach().float().flatten(0, -2))
        return hook

    hooks = [t.mlp.register_forward_hook(capture(i)) for i, t in enumerate(ts)]
    model.eval_mode = dict(steps=1)
    with torch.no_grad():
        score(model, rows, cal[:a.fit_rows], {'v': dict(path=path, skip=None)}, 'cuda')
    model.eval_mode = {}
    for h in hooks:
        h.remove()
    affine, out = [], dict(arm=arm, run=str(a.run), fit_rows=a.fit_rows)
    for i, t in enumerate(ts):
        x, y = torch.cat(seen[i][0]), torch.cat(seen[i][1])
        x1 = torch.cat([x, torch.ones(len(x), 1, device=x.device)], 1)
        sol = torch.linalg.lstsq(x1.double(), y.double()).solution.float()
        w, b = sol[:-1], sol[-1]
        res = y - (x @ w + b)
        out[f'T{i}_fit_r2'] = round(float(1 - res.pow(2).sum() / (y - y.mean(0)).pow(2).sum()), 4)
        out[f'T{i}_anchor_rms_over_input_rms'] = round(float(y.pow(2).mean().sqrt() / x.pow(2).mean().sqrt()), 4)
        dtype = next(t.mlp.parameters()).dtype
        affine.append(Affine(w.to(dtype), b.to(dtype)).cuda())
    originals = [t.mlp for t in ts]
    cases = dict(original=None, linear_fit=affine, zero=[Zero() for _ in ts])
    for name, repl in cases.items():
        for r in a.depths:
            if repl is not None:
                for t, m in zip(ts, repl):
                    t.mlp = m
            try:
                out[f'{name}_r{r}'] = nll(r)
            finally:
                for t, m in zip(ts, originals):
                    t.mlp = m
            print(name, r, round(out[f'{name}_r{r}'], 4), flush=True)
    for r in a.depths:
        out[f'linearize_cost_r{r}'] = round(out[f'linear_fit_r{r}'] - out[f'original_r{r}'], 4)
        out[f'zero_cost_r{r}'] = round(out[f'zero_r{r}'] - out[f'original_r{r}'], 4)
    (a.run/'anchor_linearize_probe.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: v for k, v in out.items() if not k.startswith(('original_', 'linear_fit_', 'zero_r'))}, indent=1))


if __name__ == '__main__':
    main()
