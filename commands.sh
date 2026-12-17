#1 +20+a
#th2-wbpa-dot-l249-results-20261217-a03
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l249_l247s56_20261217
tail -n 14 "$out/supervisor.log" | sed 's#dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_##g' | cut -c1-200
/mnt/local/conda-py311/envs/a2_env/bin/python3.11 -I -c '
import json, glob, os
for d in sorted(glob.glob("'"$out"'/run/s*/*")):
    t = d.split("/run/")[1].replace("dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_", "")
    s = os.path.join(d, "summary.json")
    if os.path.exists(s):
        n = json.load(open(s))["nll"]
        print("NLL", t, {k: round(n[k], 4) for k in ("native", "r2", "r4", "r8") if k in n}, sorted(os.listdir(d)))
    elif os.path.exists(os.path.join(d, "progress.json")):
        p = json.load(open(os.path.join(d, "progress.json"))); print("RUN", t, p["step"], p["total"])
'
ls "$out"/run/s*/*/failure.json 2>/dev/null || echo NO_FAILURE
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader
