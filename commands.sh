#1 +45+a
#th2-o35g-dot-r35read-20261229-a01
printf 'o35g read-only (council R35 / R36): R35 results (fit NLL by depth, downstream r4 / r8 summaries, table evaluation Q by depth for M / S s4 / s5 and the source checkpoints), the R36 download layout, and a background sha256 check of the 73 downloaded files against resources/r36_data_manifest.json (CPU, own tmux); never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
r=$O/dot_o35g_r35_20261228; D=/mnt/local/_data/deep-llms_th2/dot_r36_data_20261229
for i in 0 1 5 6; do echo "GPU $i: $(tail -3 $r/direct_$i.log | tr '\n' ' ' | sed "s/$P//g" | cut -c1-200)"; done
for f in $r/run/s*/*/summary.json; do echo "$(echo $f | sed "s|$r/run/||; s|$P||") $($PY -I -c "
import json,sys; d=json.load(open(sys.argv[1])); n=d['nll']; print('train_s', round(d.get('train_seconds',0)), ' '.join(f'{k} {n[k]:.4f}' for k in ('r1','r2','r4','r8','r16','r32') if k in n))" $f)"; done
for f in $r/run/s*/*/downstream_summary*.json; do echo "$(echo $f | sed "s|$r/run/||; s|$P||") $($PY -I -c "
import json,sys; d=json.load(open(sys.argv[1]))['tasks']; print(' '.join(f'{t[:4]} {100*v[\"accuracy\"]:.2f}' for t,v in d.items()))" $f)"; done
for s in 4 5; do for t in M S base; do echo "== eval s$s $t"; grep -E "^R[0-9]" $r/eval_s${s}_$t.log 2>/dev/null; tail -1 $r/eval_s${s}_$t.log 2>/dev/null | cut -c1-150; done; done
echo "== R36 files"; find $D -type f | wc -l; du -sh $D; find $D -maxdepth 3 -type d | head -20
cp scripts/r36_verify.py $r/src/scripts/ 2>/dev/null; cp resources/r36_data_manifest.json $r/src/resources/ 2>/dev/null
tmux has-session -t dot_r36verify 2>/dev/null || tmux new-session -d -s dot_r36verify -c "$r/src" "$PY -I scripts/r36_verify.py --manifest resources/r36_data_manifest.json --out $D/verify_a01.json > $D/verify_a01.log 2>&1" && echo "VERIFY STARTED"
tmux ls | grep -E "dot_r3"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
