#1 +60+a
#th2-wbpa-dot-cal-probe-20261225-p01
set -uo pipefail
printf 'READ-ONLY PROBE (never signals a process): calibration NLL tails of E3 / E4 / M16 and the pool\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
for r in dot_wbpa_l285_20261224/run/s4/${P}tr_r8b8_eqt_2x dot_wbpa_l285_20261224/run/s4/${P}tr_m4b2_eqt_2x dot_wbpa_m16_20261225/run/s4/${P}tr_m16b8_eqt_2x; do
  echo "== $(basename $r | sed "s/$P//")"
  grep '"nll_r"' "$O/$r/calibration.jsonl" 2>/dev/null | tail -n 4 | /mnt/local/conda-py311/envs/a2_env/bin/python3.11 -I -c "
import json, sys
for l in sys.stdin:
    r = json.loads(l); n = r['nll_r']
    print('step %d  r1 %.4f r2 %.4f r4 %.4f r8 %.4f r16 %.4f r32 %.4f' % ((r['step'],) + tuple(n[k] for k in ('1', '2', '4', '8', '16', '32'))))
"
done
/mnt/local/conda-py311/envs/a2_env/bin/python3.11 "$O/dot_pool_20261223/src/scripts/node_gpu_pool.py" status --pool "$O/dot_pool_20261223/state" | sed -n '/"queue"/,/"notes"/p' | sed "s/$P//g" | cut -c1-120
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
