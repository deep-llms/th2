#1 +40+a
#th2-wbpa-dot-r21read-20261226-p01
printf 'READ-ONLY: R20 queue progress; RAM-DOT phase 1 (chain12 S at k 9-11 per config and depth; DCLM NLL per config), carry16 base, DAC on chain12 sph1; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
B=$O/dot_r20b_20261226
cat $B/log_waiter.txt; cat $B/log_w*.txt 2>/dev/null | grep -E "END|WORKER_DONE" | cut -c1-120
for f in $B/ram_lm_*.log; do echo "-- $f"; grep -v Warning $f | grep -E "NLL|DONE|Error"; done
"$PY" - <<'PYEOF'
import json, os, glob
B = '/mnt/local/_outputs/deep-llms_th2/dot_r20b_20261226'
def S(res, R):
    m, p = res['measurement'][R], res['measurement_in4'][R]
    H = sum(m[k] for k in ('9', '10', '11')) / 3
    pp = sum(p[k] for k in ('9', '10', '11')) / 3
    return 100 * H, 100 * (4 * H - pp) / 3, 100 * sum(m.values()) / len(m)
for f in sorted(glob.glob(f'{B}/ram_*/post_cap.json')) + sorted(glob.glob(f'{B}/dac_*/post_cap.json')):
    tag = f.split('/')[-2]
    for cfg, r in json.load(open(f)).items():
        Rs = [R for R in ('2', '4', '6', '8', '12', '16', '24', '32') if R in r['measurement']]
        print(f'{tag:12s} {cfg:18s}', ' | '.join('R%s S %.1f TB %.1f' % (R, S(r, R)[1], S(r, R)[2]) for R in Rs))
for d in sorted(glob.glob(f'{B}/carry_*')):
    f = f'{d}/summary.json'
    if not os.path.exists(f):
        g = f'{d}/progress.json'
        print(os.path.basename(d), 'running', open(g).read()[:300] if os.path.exists(g) else '')
        continue
    s = json.load(open(f))
    print(os.path.basename(d), 'train_s', round(s['train_seconds']))
    for R, row in s['results']['measurement'].items():
        grp = lambda ks: (sum(row[str(k)]['pair'] for k in ks) / len(ks), sum(row[str(k)]['acc'] for k in ks) / len(ks))
        e, m5, h9 = grp((1, 2)), grp((5, 6, 7, 8)), grp((9, 10, 11, 12))
        q = [row[str(k)]['quad'] for k in (9, 10, 11, 12)]
        print(f'   R{R:3s} pair/acc k1-2 {100*e[0]:.1f}/{100*e[1]:.1f}  k5-8 {100*m5[0]:.1f}/{100*m5[1]:.1f}  k9-12 {100*h9[0]:.1f}/{100*h9[1]:.1f}  quad9-12 {100*sum(q)/4:.1f}')
PYEOF
