"""L228 / L229 diagnostic (13 Dec, user: "did the MoE train like a standard MoE - router, load balance?"). CPU only.

For finished MoE-T checkpoints, on a few measurement rows at r = 1 and r = 2: for each translator (0 = loop T_in,
1 = T_out) the router's normalised entropy H / ln K, mean max probability, mean load per expert (mean pi_k), the share
of tokens whose top expert is k, and the per-token spread of pi; plus the experts' weight norms and pairwise cosine
(are the experts distinct, or one map in K copies?). Writes nothing.
  python -I scripts/tmoe_router_probe.py --base <run dir> --seed 4 --arm <arm> [--arm ...] --rows <rows dir> [--n 4]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def stats(pi):
    """pi: (N, K) router probabilities."""
    K = pi.shape[-1]
    ent = -(pi.clamp_min(1e-12).log() * pi).sum(-1) / math.log(K)
    top = pi.argmax(-1)
    return dict(entropy_norm=round(float(ent.mean()), 3), max_p=round(float(pi.max(-1).values.mean()), 3),
                load=[round(float(v), 3) for v in pi.mean(0)],
                top_share=[round(float((top == k).float().mean()), 3) for k in range(K)],
                pi_std_over_tokens=round(float(pi.std(0).mean()), 4))


def expert_weights(model):
    out = []
    if getattr(model, 'tmoe_W', None) is not None:
        for i, row in enumerate(model.tmoe_W):
            ws = [lin.weight.detach().float().flatten() for lin in row]
            if model.tmoe.get('init') == 'random':  # expert 1 is T's own W
                ws = [model.translators[i].mlp.weight.detach().float().flatten()] + ws  # the we translator's W (a Linear)
            out.append(dict(translator=i, norms=[round(float(w.norm()), 2) for w in ws],
                            cos=[[round(float(torch.nn.functional.cosine_similarity(a, b, 0)), 3) for b in ws] for a in ws]))
    elif getattr(model, 'tmoe_A', None) is not None:
        for i in range(model.tmoe_A.shape[0]):
            ws = [(model.tmoe_B[i, k].float() @ model.tmoe_A[i, k].float()).flatten() for k in range(model.tmoe_A.shape[1])]
            out.append(dict(translator=i, norms=[round(float(w.norm()), 2) for w in ws],
                            cos=[[round(float(torch.nn.functional.cosine_similarity(a, b, 0)), 3) for b in ws] for a in ws]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--arm', action='append', required=True)
    p.add_argument('--rows', type=Path, required=True)
    p.add_argument('--n', type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(4)
    from efficient_llm.warm_order.loop_screen import config_for, make_model, native_path
    from scripts.local_screen import load as load_rows
    rows, ids, _ = load_rows(a.rows)
    x = rows.batch(ids['measurement'][:a.n], 'cpu')
    for arm in a.arm:
        state = torch.load(a.base / f's{a.seed}' / arm / 'terminal.pt', map_location='cpu', weights_only=False)
        if state['arm'] != arm:
            raise ValueError('checkpoint identity mismatch')
        model = make_model(config_for(arm), arm)
        model.load_state_dict(state['model'])
        model.eval()
        seen = {}
        orig = model._tx

        def spy(i, s, e, anchors=None, _orig=orig, _model=model):
            with torch.no_grad():
                if getattr(_model, 'tmoe', None) is not None:
                    if _model.tmoe['route'] == 'e':
                        ne = _model.translators[i].norm_e(e).float()
                        pi = torch.softmax(torch.einsum('btd,kd->btk', ne, _model.tmoe_R[i].float()), -1)
                    else:
                        sf = s.float()
                        ns = sf * torch.rsqrt(sf.pow(2).mean(-1, keepdim=True) + 1e-6)
                        pi = torch.softmax(torch.einsum('btd,kd->btk', ns, _model.tmoe_R[i].float()), -1)
                    seen.setdefault(i, []).append(pi.reshape(-1, pi.shape[-1]))
                elif getattr(_model, 'tmoe_after', None) is not None:  # routed by the plain T's output
                    h = _model.translators[i](s, e, anchor=None if anchors is None else anchors[i]).float()
                    z = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
                    pi = torch.softmax(torch.einsum('btd,kd->btk', z, _model.tmoa_R[i].float()), -1)
                    seen.setdefault(i, []).append(pi.reshape(-1, pi.shape[-1]))
            return _orig(i, s, e, anchors)

        model._tx = spy
        res = dict(arm=arm.split('parsched_')[-1], seed=a.seed, router_R_norm=None, depths={})
        R = getattr(model, 'tmoe_R', None)
        if R is None and getattr(model, 'tmoa_R', None) is not None:
            R = model.tmoa_R
        if R is not None:
            res['router_R_norm'] = [round(float(R[i].detach().norm()), 3) for i in range(R.shape[0])]
        with torch.no_grad():
            for r in (1, 2):
                seen.clear()
                model.eval_mode = dict(steps=r)
                nll = float(model.token_losses(x, native_path(arm)).float().mean())
                res['depths'][r] = dict(nll=round(nll, 4), translators={i: stats(torch.cat(v)) for i, v in seen.items()})
        res['experts'] = expert_weights(model)
        print('TMOE_PROBE ' + json.dumps(res), flush=True)
        del model, state


if __name__ == '__main__':
    main()
