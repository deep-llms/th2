#1 +20+a
#th2-wbpa-dot-l284-depthcal-peek-20261224-a01
set -uo pipefail
date -u
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
for b in dot_wbpa_l284_20261224 dot_wbpa_l284b_20261224 dot_wbpa_l284c_20261224; do
  for f in $O/$b/run/s*/*/calibration.jsonl; do
    [ -f "$f" ] || continue
    a=$(basename $(dirname $f)); s=$(basename $(dirname $(dirname $f)))
    grep '"nll_r"' "$f" | tail -n 3 | sed "s#^#CAL $b $s ${a#$P} #" | cut -c1-260
  done
done
tmux ls 2>&1 | grep -E "dotpool" || true
