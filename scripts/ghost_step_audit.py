"""Code review round 2, F10 (12 Dec): the vendored Parcae MuonAdamW treats a missing gradient as zero and still takes a
full-size orthogonalised step along the old momentum ("ghost step"); AdamW skips such parameters. This audit lists, for
each DotPair arm and training depth r (truncated backprop as in training: r - 1 loops without gradient, the last with),
the parameters that the optimizer sends to Muon and that get NO gradient - i.e. the ones that take ghost steps.
  python -I scripts/ghost_step_audit.py --arms ARM [ARM ...] [--depths 1 2 3]
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def muon_names(model, pre_f1=False):
    """Names of the parameters the model's own optimizer grouping puts in Muon (with the F1 table tag; pre_f1: as the
    runs launched before 12 Dec 08:40, when 2-D tables of learned vectors also went to Muon)."""
    out = []
    for n, p in model.named_parameters():
        if not p.requires_grad or p.ndim != 2:
            continue
        tagged = (n + '.embed_table') if not pre_f1 and not n.endswith('.weight') and '.atoms.' not in n else n
        ln = tagged.lower()
        if any(x in ln for x in ['wte', 'embedding', 'embed', 'lm_head', 'norm', 'ln_', 'bias', 'a_log', 'dt_bias']):
            continue
        out.append(n)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arms', nargs='+', required=True)
    p.add_argument('--depths', type=int, nargs='+', default=[1, 2, 3])
    p.add_argument('--tokens', type=int, default=128)
    p.add_argument('--pre-f1', action='store_true', help='the optimizer grouping of runs launched before the F1 fix')
    a = p.parse_args()
    from efficient_llm.warm_order.loop_screen import config_for, make_model, native_path
    for arm in a.arms:
        torch.manual_seed(0)
        m = make_model(config_for(arm), arm).cuda().train()
        names = muon_names(m, a.pre_f1)
        params = dict(m.named_parameters())
        x = torch.randint(0, 1000, (2, a.tokens + 1), device='cuda')
        res = dict(arm=arm, muon_params=len(names), muon_numel=sum(params[n].numel() for n in names), ghost={})
        for r in a.depths:
            m.zero_grad(set_to_none=True)
            if hasattr(m, 'sample_steps'):
                m.sample_steps = (lambda rr: (lambda step: (rr - 1, 1)))(r)
                if getattr(m, 'f', None) is not None and m.f.get('depth_p1'):
                    m.f = dict(m.f, depth_p1=None)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = m.train_loss(x, native_path(arm), 10 ** 6, 10 ** 6 + 1)
            loss.backward()
            dead = [n for n in names if params[n].grad is None]
            res['ghost'][f'r{r}'] = dict(n=len(dead), frac_numel=round(sum(params[n].numel() for n in dead) / max(res['muon_numel'], 1), 4),
                                         names=dead[:12])
        print(json.dumps(res), flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
