#1 +20+a
#th2-o35g-dot-r54-20260101-a02
printf 'o35g R54 patch (council R54 03 Codex / 04 agy): overwrite the running R54 copy of r54_latency.py (lambda vs A0 t6/t12, bf16 fused, interleaved, A3prime path 315), r54_gate.py (lambda validity), r54_p7.py (JSD4+H for the A0 comparisons) before the queue reaches them; never signals a process\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_o35g_r54_20260101
[ -d "$out/src/scripts" ] || { echo NO_R54_SRC; exit 0; }
grep -q "lam_valid" scripts/r54_latency.py && grep -q "lam_ok" scripts/r54_gate.py && grep -q "jsd4_h4" scripts/r54_p7.py || { echo OLD_SRC; exit 0; }
ls -la --time-style=+%H:%M:%S $out/ev/ 2>/dev/null
if [ -f "$out/ev/latency.json" ]; then echo "LATENCY_ALREADY_RAN (old lambda): will need a rerun"; fi
cp scripts/r54_latency.py scripts/r54_gate.py scripts/r54_p7.py "$out/src/scripts/"
sha256sum scripts/r54_latency.py scripts/r54_gate.py scripts/r54_p7.py "$out/src/scripts/r54_latency.py" "$out/src/scripts/r54_gate.py" "$out/src/scripts/r54_p7.py" | cut -c1-16,65-
cat $out/queue.log
tmux ls 2>/dev/null | grep -E "dot_r5"
