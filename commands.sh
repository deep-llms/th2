#1 +20+a
#th2-wbpa-dot-grad-align-peek-20261224-a01
set -uo pipefail
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_grad_align_20261224
tmux ls 2>&1 | grep -E "gradalign|dotpool" || true
grep -E "PAIR|DONE|Traceback|Error|MISSING" "$out/log.txt" 2>/dev/null | cut -c1-1800 | tail -n 14
tail -n 3 "$out/log.txt" 2>/dev/null
