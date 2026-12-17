#1 +20+a
#th2-wbpa-dot-batchb-nll-20261217-a07
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l249_l247s56_20261217
grep -E "START fit|END fit|rc [1-9]" "$out/supervisor.log" | tail -n 6 | sed 's#dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_##g' | cut -c1-160
/mnt/local/conda-py311/envs/a2_env/bin/python3.11 -I -c '
import json, glob, os
for d in sorted(glob.glob("'"$out"'/run/s*/*")):
    t = d.split("/run/")[1].replace("dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_", "")
    if t.startswith(("s4/", "s6/bo")) or "/qualification" in t:
        continue
    s = os.path.join(d, "summary.json")
    if os.path.exists(s):
        n = json.load(open(s))["nll"]
        p = json.load(open(os.path.join(d, "progress.json"))) if os.path.exists(os.path.join(d, "progress.json")) else {}
        print("NLL", t, {k: round(n[k], 4) for k in ("native", "r2", "r4", "r8") if k in n}, "elapsed", round(p.get("elapsed", 0)))
    elif os.path.exists(os.path.join(d, "progress.json")):
        p = json.load(open(os.path.join(d, "progress.json"))); print("RUN", t, p["step"], p["total"])
'
ls "$out"/run/s*/*/failure.json 2>/dev/null || echo NO_FAILURE
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader
