"""Knowledge placement pilot (docs/DOT_KNOWLEDGE_PLACEMENT_20261218.md, section 3): how many random facts can a d192
DOT recall, how early in depth, and does the placement of one extra FFN budget (core / prelude / coda / both outer
blocks, with or without the exit translator) change it?

Facts: unique (subject, relation) pairs over 2,048 entity and 1,024 relation tokens, each with an independent uniform
answer among the 2,048 entities (11 bits). Nested per seed: load N uses the first N facts of one fixed draw, so every
load and every model of a seed sees the same graph. Each training example is three input tokens and one answer, and the
loss is on the answer only (the answer is never in the input):
  sr : subject, relation, Q  -> answer      rs : relation, subject, Q -> answer        (every trained fact, both)
  sr2: subject, relation, Q2 -> answer      (held-out format: trained only on a separate set of 8,192 format facts)
Each epoch shows every (fact, format) example once in a fresh order (the same order for every model of a seed). The
model, depth sampler, truncated backprop, optimizer (Muon / AdamW), Parcae schedule, clipping and runtime are those of
the DOT LM recipe (scripts/loop_screen_study.py fit); only the data and the answer-only loss differ.

Measured at depths 1, 2, 4 and 8 on up to 65,536 trained facts (a fixed random subset), the 8,192 format facts and
16,384 never-trained pairs (leakage check, chance = 1/2048): accuracy over the full vocabulary and the answer NLL
renormalised over the 2,048 entities. Readable bits per fact = 11 - (NLL averaged over sr and rs) / ln 2; readable bits
per parameter = N x mean readable bits per fact / unique trainable parameters (the tied embedding counted once).

  python scripts/dot_fact_recall.py --arm kp192_base --facts 65536 --exposures 100 --seed 1 --out <dir>
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ENT, REL = 2048, 1024
Q, Q2 = ENT + REL, ENT + REL + 1
N_MAX = 1_572_864  # the largest load (the nested draw is fixed by this, keep it constant)
N_FORMAT, N_LEAK, N_EVAL = 8192, 16384, 65536
EVAL_DEPTHS = (1, 2, 4, 8)


def make_graph(seed):
    rng = np.random.default_rng(1_000_000 + int(seed))
    pairs = rng.choice(ENT * REL, size=N_MAX + N_FORMAT + N_LEAK, replace=False)
    facts = np.stack([pairs // REL, ENT + pairs % REL, rng.integers(0, ENT, size=len(pairs))], 1).astype(np.int64)
    return dict(core=facts[:N_MAX], fmt=facts[N_MAX:N_MAX + N_FORMAT], leak=facts[N_MAX + N_FORMAT:])


def examples(f, form):
    s, r, a = f[:, 0], f[:, 1], f[:, 2]
    q = np.full_like(s, Q2 if form == 'sr2' else Q)
    x = np.stack([s, r, q] if form in ('sr', 'sr2') else [r, s, q], 1)
    return x, a


def training_pool(graph, n):
    parts = [examples(graph['core'][:n], 'sr'), examples(graph['core'][:n], 'rs'),
             *(examples(graph['fmt'], form) for form in ('sr', 'rs', 'sr2'))]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def unique_params(model):
    seen, total = set(), 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total


@torch.no_grad()
def answer_scores(model, path, x, y, depth, chunk=8192):
    model.eval()
    model.eval_mode = dict(steps=int(depth))
    nll, hit = [], []
    try:
        for i in range(0, len(x), chunk):
            with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.device.type == 'cuda'):
                h = model.readout_hidden(model.hidden(x[i:i + chunk], path))[:, -1]
            logits = F.linear(h.float(), model.embed.weight.float())
            hit.append((logits.argmax(-1) == y[i:i + chunk]).float())
            nll.append(-torch.log_softmax(logits[:, :ENT], -1).gather(1, y[i:i + chunk, None])[:, 0])
    finally:
        model.eval_mode = {}
    return torch.cat(nll), torch.cat(hit)


def measure(model, path, graph, n, eval_idx, device):
    t = lambda a: torch.as_tensor(a, device=device)
    sets = {'sr': examples(graph['core'][eval_idx], 'sr'), 'rs': examples(graph['core'][eval_idx], 'rs'),
            'heldout_sr2': examples(graph['core'][eval_idx], 'sr2'), 'format_sr2': examples(graph['fmt'], 'sr2'),
            'leak_sr': examples(graph['leak'], 'sr')}
    out = {}
    for r in EVAL_DEPTHS:
        row, nll_fact = {}, 0.
        for name, (x, y) in sets.items():
            nll, hit = answer_scores(model, path, t(x), t(y), r)
            row[name] = dict(acc=round(float(hit.mean()), 5), nll=round(float(nll.mean()), 5))
            if name in ('sr', 'rs'):
                nll_fact = nll_fact + nll / 2
        bits = BITS - nll_fact / math.log(2)
        row['bits_per_fact'] = round(float(bits.mean()), 5)
        row['readable_bits'] = round(float(bits.mean()) * n, 1)
        out[f'r{r}'] = row
    return out


BITS = math.log2(ENT)


@torch.no_grad()
def latency(model, path, device, reps=10, batch=8192):
    if device != 'cuda':
        return None
    x = torch.randint(0, ENT, (batch, 3), device=device)
    x[:, 2] = Q
    out = {}
    model.eval()
    for r in EVAL_DEPTHS:
        model.eval_mode = dict(steps=r)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for _ in range(3):
                model.hidden(x, path)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(reps):
                model.hidden(x, path)
            torch.cuda.synchronize()
        out[f'r{r}'] = round((time.time() - t0) / reps * 1e3, 3)
    model.eval_mode = {}
    return out


def run(arm, n, exposures, seed, out_dir, device='cuda', batch=4096, wd_ref_d=None, calib_points=10, save_frac=()):
    import scripts.loop_screen_study as study
    from efficient_llm.warm_order.adaptation_runtime import training_runtime
    from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
    from efficient_llm.warm_order.loop_screen import SPECS, config_for, native_path
    if not 0 < n <= N_MAX:
        raise ValueError('fact load outside the nested draw')
    graph = make_graph(seed)
    x_all, y_all = training_pool(graph, n)
    m_ex = len(x_all)
    total = math.ceil(exposures * m_ex / batch)
    SPECS[arm] = dict(SPECS[arm], steps=total)  # Muon weight-decay schedule length (this process only)
    if SPECS[arm].get('match_init'):
        SPECS[SPECS[arm]['match_init']] = dict(SPECS[SPECS[arm]['match_init']], steps=total)
    if wd_ref_d:  # calibration option: Muon weight decay scaled as for width wd_ref_d instead of d
        import efficient_llm.warm_order.parcae_official_lm as pol
        base_fn = pol.compute_scaled_muon_wd
        pol.compute_scaled_muon_wd = lambda b, d_model, d_ref=768: base_fn(b, int(wd_ref_d), d_ref)
    study.DEVICE = device
    model = study.build(config_for(arm), arm, device, seed)
    path = native_path(arm)
    peak = 6e-4 * SPECS[arm].get('lr_scale', 1.)
    opt = model.optimizer(peak)
    cur = {}

    def answer_losses(x, path_, **kw):
        h = model.readout_hidden(model.hidden(x, path_))[:, -1]
        return F.cross_entropy(F.linear(h, model.embed.weight).float(), cur['y'], reduction='none')
    model.token_losses = answer_losses
    xg, yg = torch.as_tensor(x_all, device=device), torch.as_tensor(y_all, device=device)
    rng = np.random.default_rng((int(seed), 7))
    eval_idx = np.sort(rng.choice(n, size=min(n, N_EVAL), replace=False))
    calib = examples(graph['core'][eval_idx[:8192]], 'sr')
    cx, cy = torch.as_tensor(calib[0], device=device), torch.as_tensor(calib[1], device=device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = f'{arm}_N{n}_E{exposures}_s{seed}' + (f'_wd{wd_ref_d}' if wd_ref_d else '')
    log = (out / f'{tag}.calib.jsonl').open('w')
    every = max(total // calib_points, 1)
    perms = {}

    def batch_index(lo):  # global order: consecutive per-epoch permutations, identical for every model of a seed
        parts, pos, need = [], lo, batch
        while need:
            e_, off = divmod(pos, m_ex)
            if e_ not in perms:
                perms.clear() if len(perms) > 1 else None
                perms[e_] = torch.randperm(m_ex, generator=torch.Generator().manual_seed(int(seed) * 100_003 + e_)
                                           ).to(device)
            take = min(need, m_ex - off)
            parts.append(perms[e_][off:off + take])
            pos, need = pos + take, need - take
        return torch.cat(parts)
    started, loss_acc = time.time(), torch.zeros((), device=device)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    with training_runtime(device, fast_attention=bool(SPECS[arm].get('fast_attn'))), anchor_runtime(device):
        for step in range(total):
            idx = batch_index(step * batch)
            x, cur['y'] = xg[idx], yg[idx]
            for g in opt.param_groups:
                g['lr'] = model.lr(step, total, peak) if hasattr(model, 'lr') else peak
            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                loss = model.train_loss(x, path, step, total)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            loss_acc += loss.detach()
            for fr_ in save_frac:  # intermediate checkpoints (DOT_RESEARCH_IDEAS section 3: early / middle / late)
                if step + 1 == max(int(round(float(fr_) * total)), 1):
                    torch.save(dict(arm=arm, model=model.state_dict(), facts=n, exposures=exposures, seed=seed,
                                    step=step + 1, frac=float(fr_)), out / f'{tag}_at{int(round(100 * float(fr_)))}.pt')
            if (step + 1) % every == 0 or step + 1 == total:
                _, hit = answer_scores(model, path, cx, cy, 2)
                print(json.dumps(dict(step=step + 1, epoch=round((step + 1) * batch / m_ex, 2),
                                      loss=round(float(loss_acc) / every, 4), acc_r2_sr=round(float(hit.mean()), 4),
                                      elapsed=round(time.time() - started, 1))), file=log, flush=True)
                loss_acc.zero_()
    train_s = time.time() - started
    peak_mem = torch.cuda.max_memory_allocated() / 2**30 if device == 'cuda' else None
    res = dict(arm=arm, facts=n, exposures=exposures, seed=seed, steps=total, batch=batch, examples_per_epoch=m_ex,
               wd_ref_d=wd_ref_d, unique_params=unique_params(model),
               non_embedding_params=unique_params(model) - model.embed.weight.numel(),
               train_s=round(train_s, 1), peak_mem_gib=None if peak_mem is None else round(peak_mem, 3),
               eval_facts=len(eval_idx), depths=measure(model, path, graph, n, eval_idx, device),
               latency_ms_8192x3=latency(model, path, device))
    for r, row in res['depths'].items():
        row['bits_per_param'] = round(row['readable_bits'] / res['unique_params'], 4)
    (out / f'{tag}.json').write_text(json.dumps(res, indent=1))
    torch.save(dict(arm=arm, model=model.state_dict(), facts=n, exposures=exposures, seed=seed), out / f'{tag}.pt')
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', required=True)
    p.add_argument('--facts', type=int, required=True)
    p.add_argument('--exposures', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--wd_ref_d', type=int, default=None)
    p.add_argument('--save_frac', type=float, nargs='*', default=[])
    a = p.parse_args()
    res = run(a.arm, a.facts, a.exposures, a.seed, a.out, a.device, a.batch, a.wd_ref_d, save_frac=tuple(a.save_frac))
    brief = {r: (v['sr']['acc'], v['rs']['acc'], v['heldout_sr2']['acc'], v['leak_sr']['acc'], v['bits_per_param'])
             for r, v in res['depths'].items()}
    print(json.dumps(dict(arm=a.arm, facts=a.facts, exposures=a.exposures, seed=a.seed, train_s=res['train_s'],
                          acc_sr_rs_heldout_leak_bpp=brief)))


if __name__ == '__main__':
    main()
