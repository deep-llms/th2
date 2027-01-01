"""DOT-WM pilot, phase 1a (docs/DOT_OPERATOR_WORLD_MODEL_20270101.md; council R53 revision temp/council/R53/01_codex.md):
state prediction on CausalGrid-2D (scripts/dotwm_env.py) given the action sequence. Planning / continual are later phases.

Shared by every arm (d 256, 4 heads, ff 768): Prelude (1 block) e_0 = P(emb(x_0) + emb(static) + pos), z_0 = n(e_0);
T_step h = N_step(z + anchor + p(k, u)) with p = 0.5 tanh(g) n(E_act[k, u]); T_out q = N_out(z + W_out n(c)) -> Coda (1 block)
-> head; per-layer FiLM from a table indexed by (k, u) and the layer position inside the operation (zero init), applied
as (1 + gamma) n(v) + beta before attention and FFN; the depth table: light mechanisms 1 block, heavy (4, 5) 2 blocks.
  W  DOT-WM: private operator blocks per mechanism; z <- n(z + alpha_k (M_k(h) - h)); anchor W_env n(c_env)
  A  one shared block at layer 1 for every mechanism plus one shared block at layer 2 for the heavy ones (same active
     FLOPs as W; W - A = the gain of splitting the weights)
  N  W without the final normalisation of each step (z <- z + alpha_k (M_k(h) - h))
  Z  W with the T_step anchor W_env n(e_0) (the initial state) instead of the static context
  P  (B0b, only if W passes) A with the shared FFNs widened to W's total parameter count
Loss: mean_t CE(readout(z_t), x_t) + 0.5 mean_t (1 - cos(z_t, sg(n(Prelude(x_t))))). Training: Markov mechanism sequences
without the held-out edges (dotwm_env.markov_seq), L ~ U{1..4}, batch 128, AdamW 1e-3 cosine, full backprop.
Evaluation (open-loop latent rollout from x_0; true x_t only as targets):
  rule_k     one-step board exact match (EM) per mechanism on examples that change the board (gate G0: >= 90%)
  id_L4      Markov sequences of length 4
  swap_L4    main test: P, A, B, S (A -> B held out) vs P, B, A, S (seen), same board and arguments, finals differ:
             EM of each direction, both-correct rate, per held-out pair (averaged evenly)
  swap_L2    the same without P / S (diagnostic)
  hor_L8/12  Markov sequences (seen edges only), length generalisation
  iface      on the L = 2 held-out direction: D(F_B(F_A(E(x)))) vs D(F_B(E(x_A))) error rate on boards where both steps
             are right on their own (counts reported)
  reenc_L4   the held-out L = 4 direction with decode + re-encode of the model's own predicted board after every step

  python -u scripts/dotwm_pilot.py --arm W --seed 0 --steps 20000 --out OUT
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dotwm_env as env  # noqa: E402

HEAVY = (4, 5, 6)
DEPTH = tuple(2 if k in HEAVY else 1 for k in range(env.N_MECH))
Q_DATTN, Q_HEADS, Q_FF = 1408, 22, 4224  # P_bal: 2 shared blocks = attention of W's 11 blocks (5.5x) + FFN of W's 11 blocks


def n(x):
    return F.rms_norm(x, (x.shape[-1],), eps=1e-6)


class Block(nn.Module):
    def __init__(self, d, h, ff, d_attn=None):
        super().__init__()
        self.h = h
        self.da = d_attn or d  # attention width (Q / P_bal widens it; every other arm keeps d)
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * self.da, bias=False), nn.Linear(self.da, d, bias=False)
        self.up, self.down = nn.Linear(d, 2 * ff, bias=False), nn.Linear(ff, d, bias=False)

    def forward(self, x, film=None):
        B, T, d = x.shape
        v = self.n1(x)
        if film is not None:
            v = (1 + film[0][:, None]) * v + film[1][:, None]
        q, k, vv = self.qkv(v).view(B, T, 3, self.h, self.da // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.o(F.scaled_dot_product_attention(q, k, vv).transpose(1, 2).reshape(B, T, self.da))
        v = self.n2(x)
        if film is not None:
            v = (1 + film[2][:, None]) * v + film[3][:, None]
        a, g = self.up(v).chunk(2, -1)
        return x + self.down(F.silu(g) * a)


class WM(nn.Module):
    def __init__(self, arm, d=256, h=4, ff=768, mechs=env.N_MECH, ff_shared=None):
        super().__init__()
        self.arm, self.d = arm, d
        self.emb_dyn, self.emb_stat = nn.Embedding(env.N_DYN, d), nn.Embedding(env.N_STAT, d)
        self.pos = nn.Parameter(torch.randn(env.N, d) * .02)
        self.emb_act = nn.Embedding(mechs * env.N_PARAM, d)
        self.g_arg = nn.Parameter(torch.zeros(d))
        self.film = nn.Embedding(mechs * env.N_PARAM, 2 * 4 * d)  # 2 layer positions x (g1, b1, g2, b2)
        nn.init.zeros_(self.film.weight)
        self.prelude, self.coda = Block(d, h, ff), Block(d, h, ff)
        self.head = nn.Linear(d, env.N_DYN, bias=False)
        self.w_env, self.w_out = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.n_step, self.n_out = nn.RMSNorm(d), nn.RMSNorm(d)
        self.alpha = nn.Parameter(torch.ones(mechs, d))
        if arm in ('W', 'N', 'Z'):
            self.ops = nn.ModuleList([nn.ModuleList([Block(d, h, ff) for _ in range(DEPTH[k])]) for k in range(mechs)])
        elif arm == 'Q':  # P_bal (agy R57/26): shared blocks matched to W in attention AND FFN parameters
            self.shared = nn.ModuleList([Block(d, Q_HEADS, Q_FF, d_attn=Q_DATTN) for _ in range(2)])
        else:  # A / P: shared layer-1 and layer-2 blocks
            f = ff_shared or ff
            self.shared = nn.ModuleList([Block(d, h, f), Block(d, h, f)])

    def encode(self, s, x):
        c = self.emb_stat(s) + self.pos
        return self.prelude(self.emb_dyn(x) + c), c

    def start(self, s, x0):
        e0, c = self.encode(s, x0)
        return n(e0), dict(c=c, e0=e0)

    def step(self, z, ctx, k, u):
        ku = k * env.N_PARAM + u
        p = .5 * torch.tanh(self.g_arg) * n(self.emb_act(ku))[:, None]
        anchor = self.w_env(n(ctx['e0'] if self.arm == 'Z' else ctx['c']))
        h = self.n_step(z + anchor + p)
        fl = self.film(ku).view(-1, 2, 4, self.d)
        out = torch.empty_like(z)
        for kk in torch.unique(k).tolist():
            m = k == kk
            y = h[m]
            for j in range(DEPTH[kk]):
                blk = self.ops[kk][j] if hasattr(self, 'ops') else self.shared[j]
                y = blk(y, tuple(fl[m][:, j, i] for i in range(4)))
            upd = z[m] + self.alpha[kk] * (y - h[m])
            out[m] = upd if self.arm == 'N' else n(upd)
        return out

    def readout(self, z, ctx):
        return self.head(self.coda(self.n_out(z + self.w_out(n(ctx['c'])))))


def T(a, dev):
    return torch.as_tensor(a, device=dev)


def train_loss(model, s, x, k, u):
    z, ctx = model.start(s, x[:, 0])
    L = k.shape[1]
    obs, lat = 0., 0.
    for t in range(L):
        z = model.step(z, ctx, k[:, t], u[:, t])
        obs = obs + F.cross_entropy(model.readout(z, ctx).reshape(-1, env.N_DYN).float(), x[:, t + 1].reshape(-1))
        with torch.no_grad():
            zt = n(model.encode(s, x[:, t + 1])[0])
        lat = lat + (1 - F.cosine_similarity(z.float(), zt.float(), dim=-1)).mean()
    return obs / L + .5 * lat / L, obs / L


@torch.no_grad()
def rollout(model, S, X0, K, U, reenc=False):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        z, ctx = model.start(S, X0)
        for t in range(K.shape[1]):
            z = model.step(z, ctx, K[:, t], U[:, t])
            if reenc and t < K.shape[1] - 1:
                pred = model.readout(z, ctx).argmax(-1)
                z = n(model.encode(S, pred)[0])
        return model.readout(z, ctx).argmax(-1)


@torch.no_grad()
def em(model, s, x, k, u, dev, bs=256, reenc=False):
    ok = []
    for i in range(0, len(s), bs):
        S, X, K, U = (T(a[i:i + bs], dev) for a in (s, x, k, u))
        ok.append((rollout(model, S, X[:, 0], K, U, reenc) == X[:, -1]).all(-1).cpu())
    return torch.cat(ok)


@torch.no_grad()
def evaluate(model, sets, dev, full=True):
    model.eval()
    out = {}
    for k, (s, x, kk, u) in sets['rule'].items():
        out[f'rule_{k}'] = float(em(model, s, x, kk, u, dev).float().mean())
    out['id_L4'] = float(em(model, *sets['id_L4'], dev).float().mean())
    for L in (4, 2) if full else (4,):
        f, r, both = [], [], []
        for pr, (s, xf, kf, uf, xr, kr, ur) in sets[f'swap_L{L}'].items():
            ef, er = em(model, s, xf, kf, uf, dev), em(model, s, xr, kr, ur, dev)
            f.append(float(ef.float().mean()))
            r.append(float(er.float().mean()))
            both.append(float((ef & er).float().mean()))
            out[f'swap_L{L}_{pr}'] = dict(held=f[-1], seen=r[-1], both=both[-1])
        out[f'swap_L{L}'] = dict(held=float(np.mean(f)), seen=float(np.mean(r)), both=float(np.mean(both)))
    if full:
        for L in (8, 12):
            out[f'hor_L{L}'] = float(em(model, *sets[f'hor_L{L}'], dev).float().mean())
        # interface: compose vs re-encode the true intermediate board, on the L = 2 held-out direction
        comp, reen, n_ok = 0, 0, 0
        for pr, (s, xf, kf, uf, _, _, _) in sets['swap_L2'].items():
            S, X, K, U = (T(a, dev) for a in (s, xf, kf, uf))
            step1 = (rollout(model, S, X[:, 0], K[:, :1], U[:, :1]) == X[:, 1]).all(-1)
            step2_true = (rollout(model, S, X[:, 1], K[:, 1:], U[:, 1:]) == X[:, 2]).all(-1)
            direct = (rollout(model, S, X[:, 0], K, U) == X[:, 2]).all(-1)
            good = step1 & step2_true
            n_ok += int(good.sum())
            comp += int((good & ~direct).sum())
        out['iface'] = dict(both_steps_right=n_ok, direct_wrong=comp, rate=comp / max(n_ok, 1))
        f = [float(em(model, s, xf, kf, uf, dev, reenc=True).float().mean()) for s, xf, kf, uf, *_ in sets['swap_L4'].values()]
        out['reenc_L4_held'] = float(np.mean(f))
    model.train()
    return out


def eval_sets(seed, n_pairs=2048, n_rule=512, n_id=1024):
    rng = np.random.default_rng(10_000 + seed)
    sets = dict(rule={k: env.one_step_changed(rng, n_rule, k) for k in range(6)})
    sets['id_L4'] = env.train_batch(rng, n_id, 4)
    sets['swap_L4'] = env.swap_pairs(rng, n_pairs, 4)
    sets['swap_L2'] = env.swap_pairs(rng, n_pairs // 2, 2)
    for L in (8, 12):
        sets[f'hor_L{L}'] = env.train_batch(rng, n_id, L)
    return sets


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--arm', required=True, choices=('W', 'A', 'N', 'Z', 'P', 'Q'))
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--steps', type=int, default=20000)
    a.add_argument('--bs', type=int, default=128)
    a.add_argument('--lr', type=float, default=1e-3)
    a.add_argument('--eval_every', type=int, default=2000)
    a.add_argument('--out', type=Path, required=True)
    args = a.parse_args()
    torch.manual_seed(args.seed)
    dev = 'cuda'
    ff_shared = None
    if args.arm == 'P':  # B0b: widen the two shared blocks until the total matches W
        w = sum(p.numel() for p in WM('W').parameters())
        for f in range(768, 20000, 64):
            if sum(p.numel() for p in WM('A', ff_shared=f).parameters()) >= w:
                ff_shared = f
                break
    model = WM(args.arm, ff_shared=ff_shared).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    no_wd = [p_ for nm, p_ in model.named_parameters() if nm.startswith(('film', 'alpha', 'g_arg'))]  # agy R53: wd 0 for
    rest = [p_ for nm, p_ in model.named_parameters() if not nm.startswith(('film', 'alpha', 'g_arg'))]  # FiLM / alpha / g
    opt = torch.optim.AdamW([dict(params=rest, weight_decay=.01), dict(params=no_wd, weight_decay=0.)],
                            lr=args.lr, betas=(.9, .95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: min(1., (t + 1) / 500) * .5 * (1 + math.cos(math.pi * min(t, args.steps) / args.steps)))
    rng = np.random.default_rng(args.seed)  # training stream: identical across the arms of a seed
    t_sets = time.time()
    small = eval_sets(args.seed, n_pairs=384, n_rule=128, n_id=256)
    full = eval_sets(args.seed)
    print('eval sets built in', round(time.time() - t_sets, 1), 's; params', n_params, 'ff_shared', ff_shared, flush=True)
    log, t0 = [], time.time()
    for step in range(args.steps):
        L = int(rng.integers(1, 5))
        s, x, k, u = (T(z, dev) for z in env.train_batch(rng, args.bs, L))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss, obs = train_loss(model, s, x, k, u)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        sched.step()
        if (step + 1) % args.eval_every == 0:
            ev = evaluate(model, small, dev, full=False)
            rec = dict(step=step + 1, loss=round(float(loss), 4), obs=round(float(obs), 4), t=round(time.time() - t0, 1),
                       rule_min=round(min(v for kk, v in ev.items() if kk.startswith('rule_')), 3),
                       id_L4=round(ev['id_L4'], 3), held=round(ev['swap_L4']['held'], 3), seen=round(ev['swap_L4']['seen'], 3))
            log.append(rec)
            print(json.dumps(rec), flush=True)
    train_s = time.time() - t0
    ev = evaluate(model, full, dev)
    res = dict(arm=args.arm, seed=args.seed, steps=args.steps, params=n_params, ff_shared=ff_shared,
               train_seconds=round(train_s, 1), ms_per_step=round(1000 * train_s / args.steps, 1), eval=ev, curve=log)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/f'dotwm_{args.arm}_s{args.seed}.json').write_text(json.dumps(res, indent=1))
    torch.save(model.state_dict(), args.out/f'dotwm_{args.arm}_s{args.seed}.pt')
    print(json.dumps(ev), flush=True)
    print('params', n_params, 'train_seconds', round(train_s, 1), flush=True)


if __name__ == '__main__':
    main()
