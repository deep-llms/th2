#1 +20+a
#th2-wbpa-dot-window-gradients-summary-20261218-a01
o=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l250_20261217/window_gradients
/mnt/local/conda-py311/envs/a2_env/bin/python3.11 -I -c '
import json
for f in ("results.jsonl", "init.jsonl"):
    for l in open("'"$o"'/" + f):
        r = json.loads(l)
        print(f[:4], r["arm"][-16:], r["seed"], "init" if r["init"] else "trained")
        for g, v in sorted(r["groups"].items()):
            print("   ", g.ljust(10), "k1 cos %.3f rel %.3f | k2 cos %.3f rel %.3f | |g| %.3g" % (v["k1"]["cos"] or 0, v["k1"]["rel_err"], v["k2"]["cos"] or 0, v["k2"]["rel_err"], v["norm_full"]))
'
tail -n 2 $o/results.err $o/init.err 2>/dev/null | cut -c1-150
