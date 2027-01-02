#1 +40+a
#th2-o35g-dot-r71ctl-20260102-a01
printf 'o35g: (1) R71 stop the extra seeds s3/s4 (user: 3 seeds enough) by pre-creating the lock dirs of job lines 184-305 so no worker claims them (no process is signalled; running jobs untouched); (2) P1c data fingerprints + numpy/torch versions on this node (CPU); (3) R71 / R70 / R68 progress\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
b=$O/dot_o35g_r71p1b_20260102
sed -n '184p;305p' $b/jobs.txt
n_claimed=0; for n in $(seq 184 305); do [ -d $b/lock/job$n ] && n_claimed=$((n_claimed+1)); done; echo "s3/s4 jobs already claimed: $n_claimed"
for n in $(seq 184 305); do mkdir -p $b/lock/job$n; done
ls $b/lock | wc -l
cd $O/dot_o35g_r69p1c_20260102/src && $PY - <<'PYEOF'
import sys, hashlib, numpy as np, torch
sys.path.insert(0,'scripts')
import p1c_phase16 as P
print('numpy', np.__version__, 'torch', torch.__version__)
ds = 20270101
for name, args in [('composed_test', ("composed","test",1024, ds+8)), ('composed_cal', ("composed","cal",1024, ds+7)), ('skillA_test', ("skill_a","test",1024, ds+4))]:
    m,s,n,sd = args
    d = P.generate_p1c_dataset(m, s, n, seed=sd, paired_perturbation=True, **({'pure_3step_only':True} if 'skill' in m else {}))
    h = hashlib.sha256()
    for k in sorted(d): h.update(k.encode()); h.update(np.ascontiguousarray(d[k]).tobytes())
    print(name, h.hexdigest()[:16])
rng = np.random.default_rng(ds+9000+1)
b = P.sample_p1c_batch("skill_a","train",4,rng,paired_perturbation=False)
print('train_batch_s1', hashlib.sha256(np.ascontiguousarray(b['tokens']).tobytes()).hexdigest()[:16])
PYEOF
grep -h "END" $b/worker_g*_*.log 2>/dev/null | wc -l
grep -h "rc [1-9]" $b/worker_g*_*.log 2>/dev/null | head -3
ls $b/runs/*_s[012].json 2>/dev/null | wc -l
tail -n 3 $O/dot_o35g_r70xb_20260102/queue.log
d=$O/dot_o35g_r68d2cap2_20260102
for q in $d/run/s6/*/progress.json; do [ -f $q ] && echo "$(basename $(dirname $q) | sed 's/.*parsched_//'): $(tr -d '\n ' < $q | cut -c1-80)"; done
tmux ls 2>/dev/null | grep -E "dot_r6|dot_r7"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
