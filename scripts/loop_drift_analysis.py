"""L195 (user, 10 Dec: raise the novelty - "diagnosis + two minimal fixes"): how the looped state drifts from what the
readout needs, measured on local checkpoints. For each test-time depth r it records the core output s_r (the state that
enters T_out / Parcae's C) and the coda input x_r, on held-out measurement rows, and reports:
  * identity: the fraction of positions whose own input token is the nearest output-embedding row of the (normalised)
    vector - how much token identity the state still carries after r loops
  * cos(x_r, x_1): per-token cosine of the coda input at depth r with depth 1 (how stable the readout input is)
  * cka(x_1, x_r): linear CKA between depth 1 and depth r coda inputs
  * rms of s_r and x_r
  python -I scripts/loop_drift_analysis.py --rows <rows dir> --run <base> <seed> <arm> [--run ...] [--depths 1 2 4]
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_model(base, seed, arm):
    from efficient_llm.warm_order.loop_screen import config_for, make_model
    state = torch.load(Path(base)/f's{seed}'/arm/'terminal.pt', map_location='cpu', weights_only=False)
    if state['arm'] != arm:
        raise ValueError('checkpoint identity mismatch')
    model = make_model(config_for(arm), arm)
    model.load_state_dict(state['model'])
    return model.to('cuda').eval()


def instrument(model):
    """Record (core output, coda input) of the next forward. DotPair: _out(s, ...) and the coda block's input;
    Parcae models: _pre_coda(h, e) in and out."""
    rec = {}
    if hasattr(model, 'coda_t') and hasattr(model, 'coda') and not hasattr(model, 'parcae'):  # HuginnLM
        src = model.coda_t if model.coda_t is not None else model.ln_f

        def grab_s(mod, args):
            if 'x' not in rec:  # ln_f also runs on the readout: keep only the first call of a forward
                rec.setdefault('s', args[0].detach())
        src.register_forward_pre_hook(grab_s)
        model.coda[0].register_forward_pre_hook(lambda mod, args: rec.__setitem__('x', args[0].detach()))
        weight = model.output_weight
        return rec, weight
    if hasattr(model, '_pre_coda') and hasattr(model, 'parcae'):
        orig = model._pre_coda

        def pre_coda(h, e):
            out = orig(h, e)
            rec['s'], rec['x'] = h.detach(), out.detach()
            return out
        model._pre_coda = pre_coda
        weight = model.output_weight
    else:
        orig_out = model._out

        def out_fn(s, e, pos, segments, a=None):
            rec['s'] = s.detach()
            return orig_out(s, e, pos, segments, a)
        model._out = out_fn
        model.blocks[3].register_forward_pre_hook(lambda mod, args: rec.__setitem__('x', args[0].detach()))
        weight = lambda: model.embed.weight
    return rec, weight


def identity(v, tokens, weight):
    """Fraction of positions whose input token is the argmax of normalised(v) @ W^T."""
    vn = torch.nn.functional.normalize(v.float(), dim=-1)
    hit = 0
    for i in range(0, len(vn), 2048):
        hit += int(((vn[i:i + 2048] @ weight.float().t()).argmax(-1) == tokens[i:i + 2048]).sum())
    return hit / len(vn)


def cka(a, b):
    a = a.float() - a.float().mean(0)
    b = b.float() - b.float().mean(0)
    return float((a.t() @ b).norm() ** 2 / ((a.t() @ a).norm() * (b.t() @ b).norm()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', type=Path, required=True)
    p.add_argument('--run', nargs=3, action='append', required=True, metavar=('BASE', 'SEED', 'ARM'))
    p.add_argument('--depths', nargs='+', type=int, default=[1, 2, 4])
    p.add_argument('--n_rows', type=int, default=32)
    p.add_argument('--tokens', type=int, default=8192)
    a = p.parse_args()
    from scripts.local_screen import load as load_rows
    rows, ids, _ = load_rows(a.rows)
    x_ids = ids['measurement'][:a.n_rows]
    g = torch.Generator().manual_seed(0)
    out = []
    for base, seed, arm in a.run:
        model = load_model(base, int(seed), arm)
        rec, weight = instrument(model)
        W = weight()[:50304]
        res = dict(arm=arm, seed=int(seed), depths={})
        xs = {}
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for r in a.depths:
                model.eval_mode = dict(steps=r)
                S, X, T = [], [], []
                for i in range(0, len(x_ids), 4):
                    x = rows.batch(x_ids[i:i + 4], 'cuda')
                    rec.clear()
                    model.hidden(x)
                    S.append(rec['s'].reshape(-1, rec['s'].shape[-1]))
                    X.append(rec['x'].reshape(-1, rec['x'].shape[-1]))
                    T.append(x.reshape(-1))
                S, X, T = torch.cat(S), torch.cat(X), torch.cat(T)
                if 'pick' not in res:
                    res['pick'] = True
                    pick = torch.randperm(len(T), generator=g)[:a.tokens].to(T.device)
                S, X, T = S[pick], X[pick], T[pick]
                xs[r] = X
                res['depths'][r] = dict(identity_core=identity(S, T, W), identity_coda_in=identity(X, T, W),
                                        rms_core=float(S.float().pow(2).mean().sqrt()),
                                        rms_coda_in=float(X.float().pow(2).mean().sqrt()))
            for r in a.depths:
                res['depths'][r]['cos_coda_in_vs_r1'] = float(torch.nn.functional.cosine_similarity(
                    xs[r].float(), xs[a.depths[0]].float(), dim=-1).mean())
                res['depths'][r]['cka_coda_in_vs_r1'] = cka(xs[a.depths[0]], xs[r])
        res.pop('pick', None)
        print(json.dumps(res), flush=True)
        out.append(res)
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
