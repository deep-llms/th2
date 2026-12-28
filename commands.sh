#1 +90+a
#th2-o35g-dot-r34diagread-20261228-a01
printf 'o35g (council R34, CPU only, read-only): read the DC-full diagnostic (scripts/r34_dc_diag_read.py: NLL / 3-task per case and seed, pooled paired CIs, flips, margins) and pack its small outputs (summary.json + per-item npz) into one tar.gz for a later export; also shows the PTA timing and job logs; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
out=$O/dot_o35g_r34diag_20261228
cp scripts/r34_dc_diag_read.py "$out/src/scripts/"
for i in 5 6 7; do echo "GPU $i: $(tail -1 $out/log_$i.txt | cut -c1-120)"; done
for s in 4 5 6; do ls $out/s$s | tr '\n' ' '; echo; done
(cd "$out/src" && $PY -I scripts/r34_dc_diag_read.py $out/s4 $out/s5 $out/s6)
tar -czf $out/r34diag_a01.tar.gz -C $out s4 s5 s6 && ls -l $out/r34diag_a01.tar.gz && sha256sum $out/r34diag_a01.tar.gz
tmux ls | grep -E "dot_r34"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
for i in 0 1; do echo "timing GPU $i: $(tail -3 $O/dot_o35g_r34pta_20261228/log_$i.txt 2>/dev/null | tr '\n' ' ' | cut -c1-300)"; done
for i in 2 3 4; do echo "PTA GPU $i: $(tail -2 $O/dot_o35g_r34pta_20261228/direct_$i.log 2>/dev/null | tr '\n' ' ' | cut -c1-200)"; done
