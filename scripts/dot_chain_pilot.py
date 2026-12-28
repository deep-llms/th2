"""Chain24 depth-extrapolation pilot (council R09, 26 Dec; Codex's design, docs: temp/council/R09/02_codex.md section 3).

Question: does the current DOT recurrent model (prelude -> linear T_in -> shared core looped R times -> T_out -> coda ->
tied head), shrunk to d256, solve MORE hops when run with more loops than it was ever trained with? The repaired chain task
(efficient_llm/warm_order/dot_synth.py chain24_*) has one query per row, so the s01-s11 copy shortcut is gone.

Training (one seed per job): 8,000 steps, 256 fresh graphs per step, AdamW peak 1e-3 (warm-up 256, linear decay over the
last 20%), k = 1..4 opened one by one over the first half; each step draws R uniformly from 2..8 (a hard cap at 8) and
runs R - 2 passes without gradient + 2 with gradient (backprop 2); cross-entropy on the answer token only.
Measurement: top-1 accuracy over the whole vocabulary on 2,048 fixed graphs per k in {1,2,3,4,6,8,12,16,20} at R in
{1..8, 12, 16, 24, 32}, on a measurement set and a separate calibration set.

  python scripts/dot_chain_pilot.py --arm chain24_dot --seed 4 --out DIR [--device cuda] [--steps N]
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from efficient_llm.warm_order.adaptation_runtime import measurement_runtime, training_runtime
from efficient_llm.warm_order.dot_synth import C24_CHAINS, C24_NODES, END, VOCAB, chainL_batch, chainL_spec
from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
from efficient_llm.warm_order.loop_screen import SPECS, lr_at, make_model, native_path
from efficient_llm.warm_order.model import Config

MODEL = dict(d=256, heads=4, kv_heads=4, head_dim=64, ff=768, vocab=VOCAB)
STEPS, BATCH, PEAK_LR, WARMUP, CURRICULUM = 8000, 256, 1e-3, 256, .5
TRAIN_K = (1, 2, 3, 4)
TEST_K = (1, 2, 3, 4, 6, 8, 12, 16, 20)
TEST_R = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32)
R_TRAIN = (2, 8)
EVAL_ROWS = 2048
SETS = dict(measurement=777, calibration=778)
LOG_EVERY = 500

_E3 = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_m4b2_eqtx_2x'
# the plain small DOT: the E3 recipe's model (linear T, injection, coda, we form, scaled init, pair layout) at (1, 2, 1)
SPECS['chain24_dot'] = dict(SPECS[_E3], steps=STEPS, config=dict(MODEL), dotrec=dict(
    SPECS[_E3]['dotrec'], core_layers=2, prelude_layers=1, coda_layers=1, mean_recurrence=4, backprop=2))


# D2 / CAC-DOT (council R09, Gemini; Codex to review): tau-scaled loop anchor, tau ~ U[0.35, 1] in training, sqrt(cap / R) past
# the training cap at test (efficient_llm/warm_order/dot_recurrent.py, f['cac']); the cap must match --r-train HI
for _cap in (4, 8):
    SPECS[f'chain24_cac{_cap}'] = dict(SPECS['chain24_dot'], dotrec=dict(SPECS['chain24_dot']['dotrec'],
                                                                       cac=dict(tmin=.35, rmax=_cap)))


# D1 / APR-DOT (council R09; Codex first, Gemini second): a quarter of the channels is an anchor-free register, alpha 0.5
SPECS['chain24_apr'] = dict(SPECS['chain24_dot'], dotrec=dict(SPECS['chain24_dot']['dotrec'], apr=dict(frac=.25, alpha=.5)))


QUERIES = 1  # v2 (council R09, 06): --queries 8 --batch 512 - every answer scored in training, only the first at test
CHAIN_LEN = 24  # R09 milestone: --chain-len 8 (4 x 8 nodes, test k 1..7)


def nodes():
    return C24_CHAINS * CHAIN_LEN


# R14 ablation: D2 trained with a FIXED tau = 0.675 (the mean of U[0.35, 1]) - random strength vs a weaker anchor
SPECS['chain24_cacfix4'] = dict(SPECS['chain24_dot'], dotrec=dict(SPECS['chain24_dot']['dotrec'],
                                                                  cac=dict(tmin=.35, rmax=4, fixed=.675)))
# R13 (Gemini 02): P1 / Async-DOT (sphere T_in + per-token pass skipping p = 0.4 in training) and P2 / GRR-DOT (gated
# register overwrite, d + 1 parameters); efficient_llm/warm_order/dot_recurrent.py _recur_p12
SPECS['chain24_async'] = dict(SPECS['chain24_dot'], dotrec=dict(SPECS['chain24_dot']['dotrec'], **{'async': dict(p=.4)}))
SPECS['chain24_sphere'] = dict(SPECS['chain24_dot'], dotrec=dict(SPECS['chain24_dot']['dotrec'], **{'async': dict(p=0.)}))  # sphere T_in only
SPECS['chain24_sph1'] = dict(SPECS['chain24_dot'], dotrec=dict(SPECS['chain24_dot']['dotrec'], **{'async': dict(p=0., sphere='first')}))
SPECS['chain24_sph1_pta'] = dict(SPECS['chain24_sph1'], dotrec=dict(SPECS['chain24_sph1']['dotrec'], pta=dict(kmax=1.5, eta_max=.65, eta_min=.18)))  # R34 PTA-DOT
SPECS['chain24_sph2'] = dict(SPECS['chain24_dot'], dotrec=dict(SPECS['chain24_dot']['dotrec'], **{'async': dict(p=0., sphere='later')}))
# R14: the sphere T_in + D2 (eval-time tau schedule on a sphere checkpoint; training only if the council agrees) and the
# closest prior, Chen et al. 2609.19107's whole boundary design (pass 1 reads e, Norm(s) + 0.707 e between passes and
# before the coda, no T_in / T_out), as in L250b
SPECS['chain24_sphcac'] = dict(SPECS['chain24_dot'], dotrec=dict(SPECS['chain24_dot']['dotrec'], cac=dict(tmin=.35, rmax=4),
                                                                 **{'async': dict(p=0.)}))
SPECS['chain24_boall'] = dict(SPECS['chain24_dot'], dotrec=dict(SPECS['chain24_dot']['dotrec'], final_t=False, tin_off=True,
                                                                bo=dict(where='all', alpha=1.)))  # their default (0.707 = Loop-2 tuned)
# the other closest prior (prior_sphere_agent.md): Bai et al. 2611.34276's exact flow alpha * N(s) + Delta * B N(e), as L250c
SPECS['chain24_bai'] = dict(SPECS['chain24_dot'], dotrec=dict(SPECS['chain24_dot']['dotrec'], final_t=False, tin_off=True, bai=True))
SPECS['chain24_botin'] = dict(SPECS['chain24_dot'], dotrec=dict(SPECS['chain24_dot']['dotrec'], tin_off=True,
                                                                bo=dict(where='tin', alpha=1.)))  # R15: Chen at T_in only, T_out kept
# R20 (council): sph1 + cac (the DAC evaluation needs the cac branch; same weights as chain24_sph1) and RAS-DOT
SPECS['chain24_sph1cac'] = dict(SPECS['chain24_sph1'], dotrec=dict(SPECS['chain24_sph1']['dotrec'], cac=dict(tmin=.35, rmax=4)))
SPECS['chain24_ras'] = dict(SPECS['chain24_dot'], dotrec=dict(SPECS['chain24_dot']['dotrec'], **{'async': dict(p=0., ras=True)}))
SPECS['chain24_asyrow'] = dict(SPECS['chain24_dot'], dotrec=dict(SPECS['chain24_dot']['dotrec'], **{'async': dict(p=.4, row=True)}))
SPECS['chain24_grr'] = dict(SPECS['chain24_dot'], dotrec=dict(SPECS['chain24_dot']['dotrec'], grr=dict(b0=1.)))


def config():
    return Config(**MODEL, **chainL_spec(CHAIN_LEN, QUERIES))


def make_batch(n, ks, rng):
    """Training rows: v1 one query per row; v2 min(QUERIES, 4 len(ks)) distinct (chain, k) queries per row."""
    return chainL_batch(n, ks, rng, CHAIN_LEN, QUERIES)[0]


def test_k():
    """chain24: the registered list; shorter chains: every k from 1 to chain length - 1 (Codex R12: chain12 needs 9-11)."""
    return TEST_K if CHAIN_LEN == 24 else tuple(range(1, CHAIN_LEN))


def levels_at(step, steps):
    n = 1 + min(len(TRAIN_K) - 1, int(step / (CURRICULUM * steps / len(TRAIN_K))))
    return TRAIN_K[:n]


def eval_sets(rows=EVAL_ROWS):
    out = {}
    for name, seed in SETS.items():
        rng = np.random.default_rng(seed)
        out[name] = {k: chainL_batch(rows, (k,), rng, CHAIN_LEN, 1)[0] for k in test_k()}  # one query per row (v1, v2)
    return out


@torch.no_grad()
def measure(model, arm, sets, depths, device, bits=None):
    """{set: {R: {k: accuracy}}} (top-1 over the whole vocabulary at the answer position); bits (a dict) also collects
    the per-graph correct / wrong vectors under '{set}_r{R}_k{k}' for paired bootstraps."""
    model.eval()
    res = {}
    try:
        with measurement_runtime(device), anchor_runtime(device):
            for name, by_k in sets.items():
                res[name] = {}
                for R in depths:
                    model.eval_mode['steps'] = int(R)
                    row, in4 = {}, {}
                    for k, tokens in by_k.items():
                        hit, end = [], []
                        for i in range(0, len(tokens), 512):
                            x = torch.as_tensor(tokens[i:i + 512], device=device)
                            # the FIRST query's answer: position prefix + 1, predicted from prefix (its start node)
                            p0 = 2 * nodes() + 1  # the first start node (v1 and v2); its answer follows
                            h = model.readout_hidden(model.hidden(x, native_path(arm)))[:, p0]
                            pred = F.linear(h, model.embed.weight).float().argmax(-1)
                            hit.append((pred == x[:, p0 + 1]).float())
                            # is the prediction one of the row's four chain ends (uniform guessing: 4 / 96)?
                            keys, succ = x[:, 0:2 * nodes():2], x[:, 1:2 * nodes():2]
                            end.append(((keys == pred[:, None]) & (succ == END)).any(1).float())
                        row[str(k)] = float(torch.cat(hit).mean())
                        in4[str(k)] = float(torch.cat(end).mean())
                        if bits is not None:
                            bits[f'{name}_r{R}_k{k}'] = torch.cat(hit).bool().cpu().numpy()
                    res[name][str(R)] = row
                    res.setdefault(name + '_in4', {})[str(R)] = in4
    finally:
        model.eval_mode.pop('steps', None)
    return res


def train(arm, seed, out, device='cuda', steps=STEPS, eval_rows=EVAL_ROWS, depths=TEST_R, r_train=R_TRAIN, batch=BATCH,
          optim='adamw'):
    out.mkdir(parents=True, exist_ok=False)
    SPECS[arm] = dict(SPECS[arm], steps=steps)  # the Muon weight-decay schedule length (this process only)
    if optim == 'muon':  # council R09 v2 (Gemini 08): the DOT's own MuonAdamW + schedule, as the LM and kp192 use
        import scripts.loop_screen_study as study
        study.DEVICE = device
        model = study.build(config(), arm, device, seed)
        peak = 6e-4 * SPECS[arm].get('lr_scale', 1.)
        opt = model.optimizer(peak)
    else:
        torch.manual_seed(seed)
        model = make_model(config(), arm).to(device)
        peak = PEAK_LR
        opt = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, betas=(.9, .95), eps=1e-8, weight_decay=0)
    params = sum(p.numel() for p in model.parameters())
    rng = np.random.default_rng(1000 * seed + 24)
    sets = eval_sets(eval_rows)
    log, started = [], time.time()
    with training_runtime(device), anchor_runtime(device):
        for step in range(steps):
            for g in opt.param_groups:
                g['lr'] = (model.lr(step, steps, peak) if (optim == 'muon' and hasattr(model, 'lr')) else
                           lr_at(step, steps, peak=peak, warmup=min(WARMUP, max(1, steps // 4))))
            R = int(rng.integers(r_train[0], r_train[1] + 1))  # a hard cap: never more than r_train[1] passes
            model.train()
            model.train_steps = (max(R - 2, 0), min(R, 2))  # backprop 2: R - 2 passes without gradient, then 2 with
            x = torch.as_tensor(make_batch(batch, levels_at(step, steps), rng), device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                tl = model.token_losses(x, native_path(arm))  # scored suffix: (start, answer) pairs from position prefix
                loss = tl[:, -1].mean() if QUERIES == 1 else tl[:, 1::2].mean()  # answers only (starts are unpredictable)
                if getattr(model, 'aux', None) is not None:
                    loss = loss + model.aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            model.train_steps = None
            done = step + 1
            if done % LOG_EVERY == 0 or done == steps:
                quick = measure(model, arm, {'calibration': {k: v[:256] for k, v in sets['calibration'].items()
                                                             if k in (1, 4, 8)}}, (4, 8), device)
                log.append(dict(step=done, loss=float(loss.detach()), elapsed=time.time() - started, R=R,
                                quick=quick['calibration']))
                (out/'progress.json').write_text(json.dumps(log[-1] | dict(total=steps)) + '\n')
    train_seconds = time.time() - started
    bits = {}
    results = measure(model, arm, sets, depths, device, bits)
    controls = {}
    if (SPECS[arm].get('dotrec') or {}).get('apr') is not None:  # D1 control: the register frozen after the training cap
        model.eval_mode['apr_freeze'] = int(r_train[1])
        try:
            controls['freeze'] = measure(model, arm, sets, depths, device)
        finally:
            model.eval_mode.pop('apr_freeze', None)
    if (SPECS[arm].get('dotrec') or {}).get('cac') is not None:  # the same checkpoint with tau = 1 at every depth
        if r_train[1] != SPECS[arm]['dotrec']['cac']['rmax']:
            raise ValueError('cac rmax differs from the training cap')
        model.eval_mode['cac_tau'] = 1.
        try:
            controls['tau1'] = measure(model, arm, sets, depths, device)
        finally:
            model.eval_mode.pop('cac_tau', None)
    torch.save(dict(model=model.state_dict(), arm=arm, seed=seed), out/'terminal.pt')
    np.savez_compressed(out/'bits.npz', **bits)
    summary = dict(arm=arm, seed=seed, params=params, steps=steps, batch=batch, queries=QUERIES, chain_len=CHAIN_LEN, peak_lr=peak, optim=optim, r_train=list(r_train),
                   backprop=2, train_k=TRAIN_K, train_seconds=train_seconds, results=results, controls=controls, log=log)
    (out/'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', default='chain24_dot')
    p.add_argument('--seed', type=int, default=4)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--steps', type=int, default=STEPS)
    p.add_argument('--eval-rows', type=int, default=EVAL_ROWS)
    p.add_argument('--depths', type=int, nargs='+', default=list(TEST_R))
    p.add_argument('--r-train', type=int, nargs=2, default=list(R_TRAIN), help='R drawn uniformly from LO..HI (hard cap HI)')
    p.add_argument('--queries', type=int, default=1)
    p.add_argument('--batch', type=int, default=BATCH)
    p.add_argument('--optim', default='adamw', choices=('adamw', 'muon'))
    p.add_argument('--chain-len', type=int, default=24)
    a = p.parse_args()
    global QUERIES, CHAIN_LEN
    QUERIES, CHAIN_LEN = a.queries, a.chain_len
    s = train(a.arm, a.seed, Path(a.out), a.device, a.steps, a.eval_rows, tuple(a.depths), tuple(a.r_train), a.batch, a.optim)
    for R in a.depths:
        print('R%-3d' % R, ' '.join('k%s %.3f' % (k, v) for k, v in s['results']['measurement'][str(R)].items()), flush=True)
    print('CHAIN_PILOT_DONE', a.arm, a.seed, round(s['train_seconds']), flush=True)


if __name__ == '__main__':
    main()
