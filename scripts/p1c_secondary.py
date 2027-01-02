"""P1'' secondary metrics locked by council R57/77-79 (before s1/s2 were read). CPU only, reads heal JSONs.

(a) paired-EM AUC over steps 0..1000 (paired bootstrap over the 1,024 test pairs);
(b) per-register-accuracy AUC over steps 0..500 (no per-pair vector: mean per seed only).
For each metric: LR per arm chosen on cal by that metric; strongest dense rival chosen on cal by that metric
(all dense arms, no a2 filter); also the variant that keeps each arm's primary LR* (cal AUC paired EM 0..500)
so the effect of re-selecting LR is separated from the longer horizon (Codex R57/78).

  python scripts/p1c_secondary.py --runs DIR --seed 1 [--suffix _ft20k] --out OUT.json
  python scripts/p1c_secondary.py --aggregate S0.json S1.json S2.json --out AGG.json
Validity for (a) (agy R57/79): max paired EM at step 1000 of pretrained blocks (--source pre) < 5% over arms x LR.
Multi-seed CI: paired bootstrap over the SAME pair index across seeds (all seeds share the composed test set).
"""
import argparse
import glob
import json
import os

import numpy as np

_trap = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2.0 on some nodes

DOT = ("dot_elastic", "dot_tin_only")
DENSE = ("chen_scalar", "dense_inject", "dense_norm")


def _steps(c):
    return sorted(c, key=lambda s: int(s.split("_")[1]))


def _pair_auc(c, horizon):
    ks = [k for k in _steps(c) if int(k.split("_")[1]) <= horizon]
    xs = np.array([int(k.split("_")[1]) for k in ks], float)
    v = np.array([np.asarray(c[k]["per_pair_both_correct"], float) * 100.0 for k in ks])
    return _trap(v, xs, axis=0) / horizon


def _scalar_auc(c, key, horizon):
    ks = [k for k in _steps(c) if int(k.split("_")[1]) <= horizon]
    xs = np.array([int(k.split("_")[1]) for k in ks], float)
    return float(_trap([float(c[k][key]) for k in ks], xs) / horizon)


def _boot(d, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def aggregate(paths, out_path):
    reps = [json.load(open(p)) for p in paths]
    res = {"seeds": [r["seed"] for r in reps], "pre_validity_all": all(r.get("validity_pre_lt_5_at_1000") for r in reps)}
    for lr_mode in ("reselect_lr_on_cal", "keep_primary_lr"):
        row = {}
        for key in ("dot_elastic", "dot_tin_only", "elastic_minus_tin_only"):
            per_seed = []
            for r in reps:
                m = r["metrics"]["paired_em_auc_0_1000"][lr_mode]
                e = m["dot_minus_rival"].get(key) if key in DOT else m["elastic_minus_tin_only"]
                per_seed.append(dict(seed=r["seed"], diff=e["diff"], ci95=e["ci95"]))
            V = np.array([r["pair_vectors_paired_em_auc_0_1000"][lr_mode][key] for r in reps])  # (seeds, pairs)
            rng = np.random.default_rng(0)
            bs = [V[:, rng.integers(0, V.shape[1], V.shape[1])].mean() for _ in range(4000)]
            n_gt = sum(p["ci95"][0] > 0 for p in per_seed); n_lt = sum(p["ci95"][1] < 0 for p in per_seed)
            lab = "PROMISING" if (n_gt > len(per_seed) / 2 and n_lt == 0) else ("NEGATIVE" if n_lt >= 2 else "INCONCLUSIVE")
            row[key] = dict(per_seed=per_seed, pooled_mean=round(float(V.mean()), 4),
                            pooled_ci95=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                            n_ci_gt_0=int(n_gt), n_ci_lt_0=int(n_lt), label=lab)
        res[f"paired_em_auc_0_1000/{lr_mode}"] = row
        pr = {}
        for key in DOT:
            ds = [r["metrics"]["per_reg_auc_0_500"][lr_mode]["dot_minus_rival"][key]["diff"] for r in reps]
            pr[key] = dict(per_seed=ds, mean=round(float(np.mean(ds)), 3), n_positive=int(sum(d > 0 for d in ds)))
        pr["elastic_minus_tin_only"] = [r["metrics"]["per_reg_auc_0_500"][lr_mode]["elastic_minus_tin_only"]["diff"] for r in reps]
        res[f"per_reg_auc_0_500/{lr_mode}"] = pr
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1)[:6000])


def main():
    import sys
    if "--aggregate" in sys.argv:
        i = sys.argv.index("--aggregate"); o = sys.argv.index("--out")
        return aggregate(sys.argv[i + 1:o] if o > i else sys.argv[i + 1:], sys.argv[o + 1])
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--suffix", default="_ft20k")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = DOT + DENSE
    R = {}
    for arm in arms:
        R[arm] = {}
        for f in glob.glob(os.path.join(a.runs, f"heal_spec_{arm}_s{a.seed}{a.suffix}_lr*.json")):
            r = json.load(open(f))
            R[arm][float(r["lr"])] = r
        if not R[arm]:
            raise SystemExit(f"no heal_spec files for {arm} s{a.seed}")
    prim_lr = {arm: max(R[arm], key=lambda lr: (_pair_auc(R[arm][lr]["cal_curve"], 500).mean(), -lr)) for arm in arms}
    out = dict(seed=a.seed, primary_lr_star=prim_lr, metrics={})
    specs = {
        "paired_em_auc_0_1000": (lambda c: _pair_auc(c, 1000).mean(), True),
        "per_reg_auc_0_500": (lambda c: _scalar_auc(c, "per_reg_acc_pct", 500), False),
    }
    for name, (fn, paired) in specs.items():
        res = {}
        for lr_mode in ("reselect_lr_on_cal", "keep_primary_lr"):
            if lr_mode == "reselect_lr_on_cal":
                lr = {arm: max(R[arm], key=lambda x: (fn(R[arm][x]["cal_curve"]), -x)) for arm in arms}
            else:
                lr = dict(prim_lr)
            cal = {arm: fn(R[arm][lr[arm]]["cal_curve"]) for arm in arms}
            test = {arm: fn(R[arm][lr[arm]]["test_curve"]) for arm in arms}
            rival = max(DENSE, key=lambda x: (cal[x], x))
            row = dict(lr_star=lr, cal=cal, test=test, rival_cal=rival, dot_minus_rival={})
            for da in DOT:
                diff = test[da] - test[rival]
                e = dict(diff=round(float(diff), 4))
                if paired:
                    h = 1000
                    dv = _pair_auc(R[da][lr[da]]["test_curve"], h) - _pair_auc(R[rival][lr[rival]]["test_curve"], h)
                    e["ci95"] = _boot(dv)
                    e["label"] = "CI_GT_0" if e["ci95"][0] > 0 else ("CI_LT_0" if e["ci95"][1] < 0 else "CI_CONTAINS_0")
                else:
                    e["sign"] = int(np.sign(diff))
                row["dot_minus_rival"][da] = e
            el = R["dot_elastic"][lr["dot_elastic"]]["test_curve"]
            tn = R["dot_tin_only"][lr["dot_tin_only"]]["test_curve"]
            if paired:
                dv = _pair_auc(el, 1000) - _pair_auc(tn, 1000)
                row["elastic_minus_tin_only"] = dict(diff=round(float(dv.mean()), 4), ci95=_boot(dv))
            else:
                row["elastic_minus_tin_only"] = dict(diff=round(float(test["dot_elastic"] - test["dot_tin_only"]), 4))
            res[lr_mode] = row
        out["metrics"][name] = res
    pre_max = 0.0
    pre_rows = {}
    for arm in arms:
        for f in glob.glob(os.path.join(a.runs, f"heal_pre_{arm}_s{a.seed}{a.suffix}_lr*.json")):
            r = json.load(open(f))
            v = float(r["test_curve"]["heal_1000"]["paired_em"])
            pre_rows[f"{arm}@{float(r['lr']):g}"] = v
            pre_max = max(pre_max, v)
    out["validity_pre_paired_em_at_1000_max"] = pre_max
    out["validity_pre_lt_5_at_1000"] = bool(pre_rows) and pre_max < 5.0
    out["pre_paired_em_at_1000"] = pre_rows
    # per-pair vectors for the pooled multi-seed bootstrap (same pair index across seeds; agy R57/79)
    vec = {}
    for lr_mode, row in out["metrics"]["paired_em_auc_0_1000"].items():
        lr = row["lr_star"]; rival = row["rival_cal"]
        vec[lr_mode] = {da: [round(float(x), 4) for x in (_pair_auc(R[da][lr[da]]["test_curve"], 1000) - _pair_auc(R[rival][lr[rival]]["test_curve"], 1000))] for da in DOT}
        vec[lr_mode]["elastic_minus_tin_only"] = [round(float(x), 4) for x in (_pair_auc(R["dot_elastic"][lr["dot_elastic"]]["test_curve"], 1000) - _pair_auc(R["dot_tin_only"][lr["dot_tin_only"]]["test_curve"], 1000))]
    out["pair_vectors_paired_em_auc_0_1000"] = vec
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print("validity pre paired EM@1000 max", round(pre_max, 3), "ok" if out["validity_pre_lt_5_at_1000"] else "FAIL")
    for name, res in out["metrics"].items():
        for lr_mode, row in res.items():
            print(name, lr_mode, "rival", row["rival_cal"], json.dumps(row["dot_minus_rival"]), "el-tin", json.dumps(row["elastic_minus_tin_only"]))


if __name__ == "__main__":
    main()
