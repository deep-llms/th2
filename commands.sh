#1 +600+a
#th2-o35g-dot-r29read-20261228-a01
printf 'READ-ONLY (o35g): R29 read - LDAC vs C0-Sphere on carry28_linked with the locked rule (scripts/r29_analysis.py: R* on calibration, fresh 881, new-solve count), the (c) step 2 pass-6 prefix swap, the (c) step 1 post-cap readings; R30 waiter state; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
B=$O/dot_r29ldac_20261228
n=0; until [ "$(cat $B/log_c0sph_s*.txt $B/log_ldac_s*.txt 2>/dev/null | grep -c '^END')" -ge 6 ] || [ $n -ge 18 ]; do sleep 30; n=$((n+1)); done; echo "waited $((n*30)) s"
cat $B/log_*.txt 2>/dev/null
for f in $B/*.log; do tail -c 600 "$f" | grep -q "Error\|Traceback" && { echo "ERR $f"; tail -4 "$f" | cut -c1-200; }; done
"$PY" -I scripts/r29_analysis.py $B 2>&1 | cut -c1-420
echo '=== (c) step 2: pass-6 prefix swap'
grep -v "^PARITY" $B/patch.log 2>/dev/null | cut -c1-220
echo '=== (c) step 1: post-cap readings (measurement set 877)'
for f in $B/c1_*.log; do echo "--- $(basename $f .log)"; grep -E "^(base|pfix5|vhold) " "$f" | cut -c1-330; done
echo '=== R30 waiters'
for i in 0 1 2 3 4 5 6 7; do echo "GPU $i: $(tail -1 $O/dot_o35g_r30dc_20261228/direct_$i.log 2>/dev/null | cut -c1-150)"; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
