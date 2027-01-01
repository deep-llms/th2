"""P5 step-1 diagnostic (Codex R57/08): is dot_uniform12 memorising, or not learning at all?

Reads a saved P5 checkpoint and, at that one checkpoint, reports cross-entropy and exact-match
split by (direction, qop) on a fixed train sample and on the whole ID-dev set, next to the
train-frequency table of the same (direction, qop) cell. For qop 0 it also scores each answer
component separately (forward: y//3 and y%3; inverse: y//4 and y%4) by summing the 12 class
probabilities per component value before the argmax.

Schedules: 'canon' = canonical pair (0, 1) as in the default eval; 'rand' = one uniformly drawn
schedule per sample (seeded), matching the training distribution of dot_uniform12.

Eval only; no training, no file writes except --out.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p5_net as P  # noqa: E402
import p5_workspace as p5w  # noqa: E402


def run_model(model, ds, idx, sched_mode, device, rng_seed=123, bs=256):
    logits_all = []
    g = torch.Generator().manual_seed(rng_seed)
    for s in range(0, len(idx), bs):
        j = idx[s:s + bs]
        t = lambda k, dt: torch.as_tensor(ds[k][j], dtype=dt, device=device)  # noqa: E731
        sym = t("sym", torch.long)
        b = len(j)
        if sched_mode == "canon":
            is_inv = sym[:, 0] == p5w.TOK_TASK_INV
            f = torch.where(is_inv, torch.full((b,), P.SCHED_IDX_INV_DEFAULT, device=device),
                            torch.full((b,), P.SCHED_IDX_FWD_DEFAULT, device=device))
        elif sched_mode == "rand":
            f = torch.randint(0, P.N_SCHEDULES, (b,), generator=g).to(device)
        else:
            f = torch.full((b,), int(sched_mode), dtype=torch.long, device=device)
        with torch.inference_mode():
            out = model(t("pos", torch.float32), t("vel", torch.float32), t("charge", torch.long),
                        t("group", torch.long), t("grid", torch.float32), sym,
                        t("sensor_anchors", torch.float32), forced_sched_idx=f)
        logits_all.append(out["logits"].float().cpu())
    return torch.cat(logits_all, 0)


def freq_table(train_ds):
    qop = P._extract_qop_ids(train_ds)
    tab = {}
    for d in (0, 1):
        for q in (0, 1, 2):
            m = (train_ds["task_dir"] == d) & (qop == q)
            cnt = np.bincount(train_ds["answer"][m], minlength=12).astype(np.float64) + 0.5
            tab[(d, q)] = cnt / cnt.sum()
    return tab


def components(d):
    # qop 0 decompositions (p5_workspace.py: forward 3*min(a,3)+min(b,2); inverse 4*g+min(n,3))
    return (lambda y: y // 3, 4, lambda y: y % 3, 3) if d == 0 else (lambda y: y // 4, 3, lambda y: y % 4, 4)


def summarise(logits, ds, idx, tab):
    y = torch.as_tensor(ds["answer"][idx], dtype=torch.long)
    dirs = ds["task_dir"][idx]
    qop = P._extract_qop_ids({k: ds[k][idx] for k in ("sym", "task_dir")})
    lp = F.log_softmax(logits, -1)
    ce = -lp.gather(1, y[:, None])[:, 0].numpy()
    em = (logits.argmax(-1) == y).numpy().astype(np.float64)
    prob = lp.exp().numpy()
    res = {}
    for d in (0, 1):
        for q in (0, 1, 2):
            m = (dirs == d) & (qop == q)
            if not m.any():
                continue
            ft = tab[(d, q)]
            yy = y.numpy()[m]
            r = {
                "n": int(m.sum()),
                "ce_model": round(float(ce[m].mean()), 4),
                "ce_freq": round(float(-np.log(ft[yy]).mean()), 4),
                "em_model": round(100 * float(em[m].mean()), 2),
                "em_freq_majority": round(100 * float((yy == ft.argmax()).mean()), 2),
            }
            if q == 0:
                fa, na, fb, nb = components(d)
                classes = np.arange(12)
                for name, fn, nv in (("c1", fa, na), ("c2", fb, nb)):
                    cv = fn(classes)
                    pc = np.stack([prob[m][:, cv == v].sum(1) for v in range(nv)], 1)
                    fc = np.array([ft[cv == v].sum() for v in range(nv)])
                    yc = fn(yy)
                    r[f"{name}_acc_model"] = round(100 * float((pc.argmax(1) == yc).mean()), 2)
                    r[f"{name}_acc_freq"] = round(100 * float((yc == fc.argmax()).mean()), 2)
            res[f"dir{d}_qop{q}"] = r
    res["all"] = {"ce_model": round(float(ce.mean()), 4), "em_model": round(100 * float(em.mean()), 2)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train-sample", type=int, default=4096)
    ap.add_argument("--cache-dir", default=P.DEFAULT_CACHE_DIR)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-train", type=int, default=48000, help="train cache size the checkpoint was trained on")
    ap.add_argument("--fresh-id", type=int, default=0, help="also score N fresh ID scenes (split 2201, run_seed 9071)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.set_num_threads(8)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    train_ds, eval_sets, _ = P.prepare_or_load_p5_caches(seed=a.seed, n_train=a.n_train, cache_dir=a.cache_dir, workers=a.workers)
    cfg = P.P5NetConfig(**ck["cfg"])
    ref = P.P5NetConfig(arm="dot_router", d=cfg.d, heads=cfg.heads, head_dim=cfg.head_dim, ff=cfg.ff)
    target_ef = sum(p.numel() for p in P.TriModalWorkspaceModel(ref).parameters() if p.requires_grad)
    model = P.TriModalWorkspaceModel(cfg, target_ef_params=target_ef)
    model.load_state_dict(ck["state_dict"])
    device = torch.device(a.device)
    model.to(device).eval()
    # frequency table always from the first 48k train scenes (per-index seeding: identical across cache sizes)
    tab = freq_table({k: v[:48000] for k, v in train_ds.items()})
    rng = np.random.default_rng(777)
    tr_idx = np.sort(rng.choice(train_ds["answer"].shape[0], a.n_train_sample, replace=False))
    dev = eval_sets["id_dev"]
    dv_idx = np.arange(dev["answer"].shape[0])
    sets = [("train_sample", train_ds, tr_idx), ("id_dev", dev, dv_idx)]
    if a.fresh_id > 0:
        fr = P.generate_p5_dataset(2201, a.fresh_id, P.LOCKED_P5_DATA_SEED, 9071, expand_ood_rotations=False, workers=a.workers)
        sets.append(("fresh_id", fr, np.arange(fr["answer"].shape[0])))
    out = {"ckpt": a.ckpt, "arm": cfg.arm, "best_step": ck.get("best_step"), "n_train": a.n_train, "fresh_id": a.fresh_id}
    modes = ["canon", "rand"] if cfg.arm == "dot_uniform12" else ["canon" if cfg.arm != "fixed_single" else str(cfg.fixed_sched_idx)]
    for mode in modes:
        for name, ds, idx in sets:
            lg = run_model(model, ds, idx, mode, device)
            out[f"{name}_{mode}"] = summarise(lg, ds, idx, tab)
            print(name, mode, json.dumps(out[f"{name}_{mode}"]["all"]), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
