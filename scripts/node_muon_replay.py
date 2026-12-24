"""NSD-Muon check (25 Dec; agreed CPU / eval-only check (b), Gemini's proposal with Codex's control): does ONE one-loop
gradient, written into Muon's momentum, move the later Muon updates (and the deep loss) more than one ordinary deep
gradient does?

Gradient replay at FIXED weights (a snapshot of a plain r32 fit), real training rows from the snapshot step on, the
training clip (global norm 1). Every Muon group of the model's own MuonAdamW is simulated with the vendored muon_step
math (momentum lerp, Nesterov lerp, bf16 Newton-Schulz, NorMuon second moment), four scenarios in lockstep:
  A  : warm deep steps, the R = 1 gradient G1 (written into m, v), post deep steps
  B  : the same, but the G1 step's m / v writes are discarded (its own update is applied) - NSD-Muon
  C  : warm, one extra DEEP gradient Gx in place of G1 (written), post   (control)
  Cp : C with Gx's m / v writes discarded
Reported per repeat: the later-update influence of G1, sum over post steps of ||u_A - u_B||_F, against the same for a
deep step (C vs Cp); the final weight gaps; first-order deep-loss effects <g16, W_A - W_B> and <g16, W_C - W_Cp> (g16 the
gradient of the 16-loop loss on independent rows); Gemini's amplification A = (||NS(U) - NS(U0)|| / ||NS(U0)||) /
(||U - U0|| / ||U0||) at the injection step (U0 without the new gradient), for G1 and for Gx.
  python scripts/node_muon_replay.py --rows ROWS --run RUN --snapshot step018240.pt --arm ARM --seed 4 --device cuda \
      --warm 20 --post 35 --repeats 2 --output OUT.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

COEFFS = [(8.156554524902461, -22.48329292557795, 15.878769915207462),
          (4.042929935166739, -2.808917465908714, 0.5000178451051316),
          (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
          (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
          (2.3465413258596377, -1.7097828382687081, 0.42323551169305323)]


def ns(g, steps=5):
    import torch
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    tall = g.size(-2) > g.size(-1)
    for a, b, c in COEFFS[:steps]:
        if tall:
            A = X.mT @ X
            X = a * X + X @ (b * A + c * (A @ A))
        else:
            A = X @ X.mT
            X = a * X + (b * A + c * (A @ A)) @ X
    return X.float()


def muon_update(g, m, v, mom, b2, rd):
    """The vendored muon_step without the parameter write: returns (update, new m, new v) (float32)."""
    m2 = m + (g - m) * (1 - mom)
    u_in = g + (m2 - g) * mom
    X = ns(u_in)
    v_mean = X.square().mean(dim=rd, keepdim=True)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * X.size(rd)).sqrt()
    v2 = v + (v_mean - v) * (1 - b2)
    scale = v2.clamp_min(1e-10).rsqrt()
    v_new = ((v_mean * X.size(rd)) * scale.square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    return X * (scale * (v_norm / v_new.clamp_min(1e-10))), m2, v2, u_in


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rows', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--snapshot', required=True, help='ckpt/<name> inside the run, or terminal.pt')
    p.add_argument('--arm', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
    p.add_argument('--warm', type=int, default=20)
    p.add_argument('--post', type=int, default=35)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--deep', type=int, nargs=2, default=[25, 8], help='(n no-grad, k grad) of the deep steps')
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    import torch
    import scripts.loop_screen_study as loop
    from efficient_llm.warm_order.loop_screen import STEPS, config_for, native_path
    from scripts.local_screen import load
    from scripts.anchor_long_study import anchor_runtime
    from efficient_llm.warm_order.adaptation_runtime import training_runtime
    from efficient_llm.warm_order.loop_screen import SPECS
    fa = bool(SPECS[a.arm].get('fast_attn'))
    rows, ids, manifest = load(Path(a.rows))
    model = loop.build(config_for(a.arm), a.arm, a.device, a.seed)
    sp = Path(a.run) / ('terminal.pt' if a.snapshot == 'terminal.pt' else f'ckpt/{a.snapshot}')
    state = torch.load(sp, map_location=a.device, weights_only=False)
    if state.get('arm') not in (None, a.arm) or state.get('seed') not in (None, a.seed):
        raise SystemExit(f"checkpoint is {state.get('arm')} seed {state.get('seed')}")
    model.load_state_dict(state['model'])
    step0 = int(state.get('step', 0))
    del state
    path = native_path(a.arm)
    opt = loop.make_optimizer(model, a.arm)
    groups = [g for g in opt.param_groups if g['kind'] == 'muon' and g['params']]
    total = STEPS[a.arm]
    lr = float(loop.step_lr(model, a.arm, step0, total))
    from scripts.local_screen import seed_rows
    tr = seed_rows(ids, manifest['files'], a.seed)[1]  # the seed's training order (its own rows first, as the trainer)
    model.train()

    def grads(steps, start):
        x = rows.batch(tr[start * loop.BATCH:start * loop.BATCH + a.batch], a.device)
        model.zero_grad(set_to_none=True)
        model.train_steps = tuple(steps)
        with training_runtime(a.device, fast_attention=fa), anchor_runtime(a.device), torch.autocast(a.device, dtype=torch.bfloat16):
            loss = model.token_losses(x, path).mean()
        loss.backward()
        model.train_steps = None
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        return [torch.stack([(q.grad if q.grad is not None else torch.zeros_like(q)).float() for q in g['params']])
                for g in groups], float(loss)

    meas = ids['measurement']
    xe = rows.batch(meas[:a.batch], a.device)
    model.zero_grad(set_to_none=True)
    model.train_steps = (8, 8)  # the 16-loop loss, full window over the last 8 passes
    with training_runtime(a.device, fast_attention=fa), anchor_runtime(a.device), torch.autocast(a.device, dtype=torch.bfloat16):
        l16 = model.token_losses(xe, path).mean()
    l16.backward()
    model.train_steps = None
    g16 = [torch.stack([(q.grad if q.grad is not None else torch.zeros_like(q)).float() for q in g['params']]) for g in groups]
    meta = dict(arm=a.arm, seed=a.seed, snapshot=sp.name, step=step0, lr=lr, deep=a.deep, batch=a.batch,
                muon_params=int(sum(t.numel() for t in g16)), repeats=[])
    t0 = time.time()
    for rep in range(a.repeats):
        base = step0 + 1 + rep * (a.warm + a.post + 3)
        S = {k: [dict(m=torch.zeros_like(t), v=None, D=torch.zeros_like(t)) for t in g16] for k in ('A', 'B', 'C', 'Cp')}
        infl = dict(R1=0., deep=0.)
        amp = dict(R1=[], deep=[])

        def apply(key, gl, write=True):
            ups = []
            for i, (g, grp) in enumerate(zip(gl, groups)):
                st = S[key][i]
                shape = g.shape[-2:]
                rd = -1 if shape[-2] >= shape[-1] else -2
                if st['v'] is None:
                    vs = (g.shape[0], shape[-2], 1) if shape[-2] >= shape[-1] else (g.shape[0], 1, shape[-1])
                    st['v'] = torch.zeros(vs, device=g.device)
                u, m2, v2, _ = muon_update(g, st['m'], st['v'], float(grp['momentum']), float(grp.get('beta2', .95)), rd)
                scale = lr * max(1., shape[-2] / shape[-1]) ** .5
                st['D'] -= scale * u
                if write:
                    st['m'], st['v'] = m2, v2
                ups.append(scale * u)
            return ups

        losses = []
        for j in range(a.warm):
            gl, ls = grads(a.deep, base + j)
            losses.append(ls)
            for k in S:
                apply(k, gl)
        g1, l1 = grads((0, 1), base + a.warm)
        gx, lx = grads(a.deep, base + a.warm + 1)
        for name, g_new, key in (('R1', g1, 'A'), ('deep', gx, 'C')):
            for i, (g, grp) in enumerate(zip(g_new, groups)):
                st = S[key][i]
                mom = float(grp['momentum'])
                u_in = g + (st['m'] + (g - st['m']) * (1 - mom) - g) * mom
                u0 = (st['m'] * mom) * mom  # the same Nesterov input with the new gradient set to zero
                d_ns = (ns(u_in) - ns(u0)).norm() / ns(u0).norm().clamp_min(1e-12)
                d_in = (u_in - u0).norm() / u0.norm().clamp_min(1e-12)
                amp[name].append(float(d_ns / d_in.clamp_min(1e-12)))
        apply('A', g1, True)
        apply('B', g1, False)
        apply('C', gx, True)
        apply('Cp', gx, False)
        for j in range(a.post):
            gl, ls = grads(a.deep, base + a.warm + 2 + j)
            losses.append(ls)
            ua, ub, uc, ucp = (apply(k, gl) for k in ('A', 'B', 'C', 'Cp'))
            infl['R1'] += float(sum((x - y).norm() for x, y in zip(ua, ub)))
            infl['deep'] += float(sum((x - y).norm() for x, y in zip(uc, ucp)))
        gap = lambda k1, k2: float(torch.sqrt(sum(((s1['D'] - s2['D']) ** 2).sum() for s1, s2 in zip(S[k1], S[k2]))))
        dl = lambda k1, k2: float(sum((g * (s1['D'] - s2['D'])).sum() for g, s1, s2 in zip(g16, S[k1], S[k2])))
        upd_norm = float(torch.sqrt(sum((s['D'] ** 2).sum() for s in S['C'])))
        r = dict(rep=rep, loss_deep_mean=sum(losses) / len(losses), loss_r1=l1, loss_extra_deep=lx,
                 later_influence_R1=infl['R1'], later_influence_deep=infl['deep'],
                 influence_ratio=infl['R1'] / max(infl['deep'], 1e-30),
                 final_gap_AB=gap('A', 'B'), final_gap_CCp=gap('C', 'Cp'), total_update_norm_C=upd_norm,
                 dL16_AB=dl('A', 'B'), dL16_CCp=dl('C', 'Cp'),
                 amp_R1_median=sorted(amp['R1'])[len(amp['R1']) // 2], amp_deep_median=sorted(amp['deep'])[len(amp['deep']) // 2],
                 amp_R1_max=max(amp['R1']), amp_deep_max=max(amp['deep']), seconds=round(time.time() - t0))
        meta['repeats'].append(r)
        print(json.dumps(r), flush=True)
    Path(a.output).write_text(json.dumps(meta, indent=1))
    print('MUON_REPLAY_DONE', flush=True)


if __name__ == '__main__':
    main()
