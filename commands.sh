#1 +20+a
#th2-o35g-dot-r50chk-20261231-a02
printf 'o35g read-only: R50 timing, queue, Huginn s4 progress; never signals a process\n'
date -u
b=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r49paper_20261231
cat $b/queue.log
for f in $b/direct_s*.log; do echo "$(basename $f): $(grep -E 'STAGE|END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-300)"; done
tail -c 1500 $b/direct_s4_udrop10.log 2>/dev/null
for p in $b/run/s*/*/progress.json; do echo "$p: $(tr -d '\n ' < $p | cut -c1-110)"; done | sed "s|$b/run/||; s|dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_||"
c=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r50paper_20261231
cat $c/queue.log; grep -v Warn $c/timing.log 2>/dev/null | tail -6
tmux ls 2>/dev/null | grep -E "dot_r49|dot_r50"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
for p in $c/run/s*/*/progress.json; do echo "$p: $(tr -d '\n ' < $p | cut -c1-120)"; done | sed "s|$c/run/||"
for f in $c/direct_s*.log; do echo "$(basename $f): $(grep -E 'STAGE|END|Error|Traceback|Killed' $f | tr '\n' ' ' | cut -c1-300)"; done
cat $c/evjob.log 2>/dev/null
for x in $b/stat/*.jsonl; do [ -s $x ] && echo "R49 $(basename $x) $(wc -c < $x) bytes"; done
for x in $c/stat/*.jsonl; do [ -s $x ] && { echo "-- $(basename $x)"; head -c 2500 $x; echo; }; done
for x in $c/stat/*.err; do [ -s $x ] && { echo "-- $(basename $x)"; grep -v Warn $x | grep -v "detach\|core_params" | tail -2; }; done
