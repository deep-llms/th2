"""MoE dispatch check on a GPU (user, 15 Dec: "optimise all MoE first"): SparseTMoE 'grouped' (F.grouped_mm), 'bmm'
and 'sorted' give the same outputs and gradients (bf16 autocast, as in training), and their fwd + bwd time against a
dense SwiGLU FFN of the same active width. Read-only (random weights). Prints one line per case.
  python scripts/moe_dispatch_check.py [--n 16384]
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efficient_llm.warm_order.dot_recurrent import SparseTMoE, TMLP  # noqa: E402


def run(m, x, disp):
    m.dispatch = disp
    m.zero_grad(set_to_none=True)
    x.grad = None
    with torch.autocast('cuda', torch.bfloat16):
        y = m(x, x)
    (y.float().square().mean() + sum(m.pop_aux())).backward()
    return y.detach().float(), x.grad.detach().float().clone(), [p.grad.detach().float().clone() for p in m.parameters()]


def step(m, x, disp):
    m.dispatch = disp
    m.zero_grad(set_to_none=True)
    x.grad = None
    with torch.autocast('cuda', torch.bfloat16):
        y = m(x, x)
    (y.float().square().mean() + sum(m.pop_aux())).backward()


def timeit(f, it=30):
    for _ in range(5):
        f()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(it):
        f()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / it * 1e3


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=16384)
    a = p.parse_args()
    print('torch', torch.__version__, 'grouped_mm', hasattr(F, 'grouped_mm'), torch.cuda.get_device_name(), flush=True)
    d = 768
    torch.manual_seed(0)
    x = torch.randn(1, a.n, d, device='cuda', requires_grad=True)
    cases = [('olmoe 64x384 k8', SparseTMoE(d, 64, 8, kind='swiglu', hidden=384), TMLP(d, d, 3072)),
             ('fine 16x384 k4', SparseTMoE(d, 16, 4, kind='swiglu', hidden=384), TMLP(d, d, 1536)),
             ('mixtral linear 8 k2', SparseTMoE(d, 8, 2, kind='linear'), torch.nn.Linear(d, d, bias=False))]
    for name, m, dense in cases:
        m, dense = m.cuda().train(), dense.cuda()
        m.lb_norm = True
        # review OPT-1: fp32 without autocast (qualify / calibration / evaluation) - grouped must fall back, exact
        with torch.no_grad():
            m.eval()
            outs = {}
            for disp in ('sorted', 'bmm', 'grouped'):
                m.dispatch = disp
                outs[disp] = m(x.detach()[:, :2048], x.detach()[:, :2048]).float()
            m.train()
        print(f'{name:20s} fp32 eval max |grouped - sorted| {float((outs["grouped"] - outs["sorted"]).abs().max()):.2e} '
              f'|bmm - sorted| {float((outs["bmm"] - outs["sorted"]).abs().max()):.2e}', flush=True)
        ref = run(m, x, 'sorted')
        for disp in ('bmm', 'grouped'):
            out = run(m, x, disp)
            dy = float((out[0] - ref[0]).abs().max() / ref[0].abs().max())
            dx = float((out[1] - ref[1]).abs().max() / ref[1].abs().max())
            dw = max(float((g - r).abs().max() / r.abs().max().clamp_min(1e-12)) for g, r in zip(out[2], ref[2]))
            print(f'{name:20s} {disp:8s} rel max diff: out {dy:.2e} dx {dx:.2e} dW {dw:.2e}', flush=True)

        def fd():
            dense.zero_grad(set_to_none=True)
            x.grad = None
            with torch.autocast('cuda', torch.bfloat16):
                y = dense(x)
            y.float().square().mean().backward()
        t = {'dense': timeit(fd)}
        for disp in ('sorted', 'bmm', 'grouped'):
            t[disp] = timeit(lambda: step(m, x, disp))
        print(f'{name:20s} ms fwd+bwd: ' + ' '.join(f'{k} {v:.2f}' for k, v in t.items())
              + f' | grouped/dense {t["grouped"] / t["dense"]:.2f} bmm/dense {t["bmm"] / t["dense"]:.2f}', flush=True)


if __name__ == '__main__':
    main()
