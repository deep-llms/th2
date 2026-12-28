"""R34 (Codex 07): the fused PTA path (training on CUDA, one compiled kernel per pass kind) against the eager path (and an eager repeat as the noise floor), on
CUDA under the trainer's own runtime and BF16 autocast: same weights with theta != 0, same batch, R = 2 and R = 4 with
the M3 backprop window (train_steps = (R - 2, 2)). Reports the loss and the gradients of theta and of each core gate
weight (relative L2 difference, cosine).
  CUDA_VISIBLE_DEVICES=0 python -u scripts/r34_pta_parity.py --out FILE
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch', type=int, default=8)
    a = p.parse_args()
    import scripts.loop_screen_study as study
    from efficient_llm.warm_order.adaptation_runtime import training_runtime
    from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
    from efficient_llm.warm_order.loop_screen import SPECS, STEPS, config_for, native_path
    P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
    arm = P + 'tr_m2b2_sph1_pta_eqt_2x'
    study.DEVICE = 'cuda'
    config = config_for(arm)
    model = study.build(config, arm, 'cuda', 4).train()
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for b in model._pta:
            b.pta_theta.copy_((torch.randn(b.pta_theta.shape, generator=g) * .5).to(b.pta_theta.device))
    length = int(getattr(config, 'seq', 0) or getattr(config, 'length', 0) or 512)
    x = torch.randint(0, int(config.vocab), (a.batch, length), generator=g).cuda()
    path = native_path(arm)
    res = {}
    for R in (2, 4):
        out = {}
        for tag, fuse in (('eager', False), ('eager2', False), ('fused', True)):
            for b in model._pta:
                b.fuse = fuse
            model.zero_grad(set_to_none=True)
            model.train_steps = (R - 2, 2)
            with training_runtime('cuda', fast_attention=bool(SPECS[arm].get('fast_attn'))), anchor_runtime('cuda'):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = model.token_losses(x, path).float().mean()
                loss.backward()
            model.train_steps = None
            out[tag] = dict(loss=float(loss), theta=torch.cat([b.pta_theta.grad.flatten().float() for b in model._pta]),
                             gate=torch.cat([b.base.gate_proj.weight.grad.flatten().float() for b in model._pta]))
        e = out['eager']
        r = dict(loss_eager=e['loss'])
        for tag in ('eager2', 'fused'):  # eager2: the run-to-run noise floor of the same eager path
            f = out[tag]
            r[f'{tag}_loss_rel'] = abs(e['loss'] - f['loss']) / abs(e['loss'])
            for k in ('theta', 'gate'):
                r[f'{tag}_{k}_rel_l2'] = float((e[k] - f[k]).norm() / e[k].norm())
                r[f'{tag}_{k}_cos'] = float(torch.nn.functional.cosine_similarity(e[k], f[k], 0))
        res[f'R{R}'] = r
        print(f'R{R}: ' + ' '.join(f'{k} {v:.6g}' for k, v in r.items()), flush=True)
    for b in model._pta:
        b.fuse = True
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()
