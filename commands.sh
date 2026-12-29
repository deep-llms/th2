#1 +60+a
#th2-o35g-dot-r42check-20261229-a01
printf 'o35g read-only: verify the R42 downloads (size + sha256 vs resources/r42_data_manifest.json); test whether #1 jobs reach the internet (HTTPS HEAD to Software Heritage S3 and to huggingface.co, 10 s timeout, nothing written); R41 H2 / H1 / P2 state; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
mkdir -p $O/dot_o35g_r42check_20261229
$PY -I scripts/r36_verify.py --manifest resources/r42_data_manifest.json --out $O/dot_o35g_r42check_20261229/verify.json && python3 -c "import json;r=json.load(open('$O/dot_o35g_r42check_20261229/verify.json'));print({k:v for k,v in r.items() if k!='files'} if isinstance(r,dict) else r)" | cut -c1-400
echo "S3 SWH: $(curl -s -m 10 -o /dev/null -w '%{http_code}' https://softwareheritage.s3.amazonaws.com/content/f76b3b840b3db0b3d8c980dc620327745383a006 2>&1)"
echo "HF: $(curl -s -m 10 -o /dev/null -w '%{http_code}' https://huggingface.co/api/datasets/IFM/MegaMath 2>&1)"
du -sh /mnt/local/_data/deep-llms_th2/dot_r42_data_20261229 2>/dev/null
h2=$O/dot_o35g_r41h2_20261229; h1=$O/dot_o35g_r41h1_20261229; p2=$O/dot_o35g_r40p2_20261229
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_
for f in $h2/eval_s*.log; do echo "== $(basename $f): $(grep -E '^R(6|8|12):' $f | awk '{print $1, $3, $7, $11}' | tr '\n' ' ')"; done
for f in $h2/diag_s*.log; do echo "== $(basename $f)"; grep -E "^(edu|opc) " $f | python3 -c "
import sys, json
for l in sys.stdin:
    k, j = l.split(' ', 1); d = json.loads(j); lip = d['lip'][1:8]
    print(k, 'lip R2-8 mean %.3f' % (sum(lip) / len(lip)))"; done
echo "== H1 queue: $(cat $h1/queue.log | tr '\n' ' ')"
for s in 4 5; do for t in m2b2 u38b2; do f=$h1/run/s$s/${P}${t}_sph1_cmpre_1x/progress.json; [ -f $f ] && echo "H1 s$s $t: $(tr -d '\n ' < $f | cut -c1-140)"; done; done
for a in m2b2 m6b2; do f=$p2/run/s4/${P}${a}_sph1_d1536_eqt_2x/progress.json; [ -f $f ] && echo "P2 $a: $(tr -d '\n ' < $f | cut -c1-140)"; done
tmux ls | grep -E "dot_r4"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
