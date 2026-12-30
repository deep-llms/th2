#1 +20+a
#th2-o35g-dot-r47read-20261231-a03
printf 'o35g read-only: DRA timing / queue, R47 progress, R48 finished results (stationarity jsonl); never signals a process\n'
sleep 480
date -u
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
d=/mnt/local/_outputs/deep-llms_th2/dot_o35g_dra_20261231
echo "== DRA"; cat $d/timing.log 2>/dev/null | grep -v Warn | tail -20; cat $d/queue.log 2>/dev/null
for f in $d/direct_s*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'STAGE|END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-300)"; done
for p in $d/run/s*/*/progress.json; do [ -f $p ] && echo "$p: $(tr -d '\n ' < $p | cut -c1-140)"; done | sed "s|$d/run/||; s|${P}tr_||"
b=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r47seeds_20261230
echo "== R47"; cat $b/queue.log 2>/dev/null
for f in $b/direct_s*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'STAGE|END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-300)"; done
for p in $b/run/s*/*/progress.json; do [ -f $p ] && echo "$p: $(tr -d '\n ' < $p | cut -c1-140)"; done | sed "s|$b/run/||; s|${P}tr_||"
c=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r48stat_20261231_a03
echo "== R48"; cat $c/queue.log 2>/dev/null
for f in $c/direct_s*.log; do [ -f $f ] && echo "$(basename $f): $(grep -E 'END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-300)"; done
for p in $c/run/s*/*/progress.json; do [ -f $p ] && echo "$p: $(tr -d '\n ' < $p | cut -c1-140)"; done | sed "s|$c/run/||; s|$P||"
for f in $c/stat/*.jsonl; do [ -s $f ] && { echo "-- $(basename $f) $(wc -c < $f) bytes"; head -c 3000 $f; echo; }; done
for f in $c/stat/*.err; do [ -s $f ] && { echo "-- $(basename $f)"; grep -v Warn $f | tail -3; }; done
ls $c/run/s*/*/ 2>/dev/null | head -40
tmux ls 2>/dev/null | grep -E "dot_dra|dot_r4[78]"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
