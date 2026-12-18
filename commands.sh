#1 +20+a
#th2-wbpa-dot-l250e-probe-summary-20261218-a01
o250=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l250_20261217
/mnt/local/conda-py311/envs/a2_env/bin/python3.11 -I -c '
import json
for l in open("'"$o250"'/l250e_probe.jsonl"):
    r = json.loads(l); ti = r["token_identity"]; st = r["stability"]
    print(r["arm"][-8:], r["seed"], {k: (v["direct"], v["probe"]) for k, v in ti.items()}, {k: st[k] for k in ("cka_s1_s2", "cka_h1_h2", "rms_s1", "rms_h1")})
'
tmux ls | grep -E "window_grad|probe" || echo NO_CPU_TMUX
wc -l $o250/window_gradients/*.jsonl 2>/dev/null
