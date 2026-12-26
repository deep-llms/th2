#1 +40+a
#th2-wbpa-dot-c8read-20261226-p01
set -uo pipefail
printf 'READ-ONLY: the chain8 milestone, the chain24 v2 D1 / D2 pilots, CQP progress and probe, fit progress and pool status; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
echo '=== chain8'; grep -v Warning $O/dot_chain8_20261226/log_job.txt 2>/dev/null | tail -n 16; cat $O/dot_chain8_20261226/cap4/s4/progress.json 2>/dev/null; echo
echo '=== chain24 v2 D1 / D2'; grep -v Warning $O/dot_chainv2_20261226/log_job.txt 2>/dev/null | grep -E "START|END|^R(1|4|8|16|32) " | tail -n 16
for f in $O/dot_wbpa_fixhxcqp_20261225/run/s4/${P}tr_m4b2_cqp_eqtx_2x $O/dot_wbpa_cap2_20261226/run/s4/${P}tr_cap2_eqtx_2x $O/dot_wbpa_cap2cac_20261226/run/s4/${P}tr_cap2_cac_eqtx_2x $O/dot_wbpa_r11_20261226/run/s4/${P}tr_cap2_apr_eqtx_2x $O/dot_wbpa_r11_20261226/run/s5/${P}tr_cap2_eqtx_2x $O/dot_wbpa_m3s6_20261226/run/s6/${P}tr_m2b2_eqt_2x $O/dot_wbpa_dotgoc5_20261226/run/s5/${P}eqw2_eqtx_2x; do
  printf '%s ' "${f##*${P}}"; "$PY" -c "import json,sys;p=json.load(open(sys.argv[1]));print('step',p.get('step'),'/',p.get('total'),'elapsed',round(p.get('elapsed',0)))" "$f/progress.json" 2>/dev/null || echo 'no progress'; test -f "$f/summary.json" && echo "   summary present"
done
echo '=== r7 probes'; tail -n 8 $O/dot_r7probe_20261226/log_job.txt 2>/dev/null
POOL=$O/dot_pool_20261223
"$PY" "$POOL/src/scripts/node_gpu_pool.py" status --pool "$POOL/state" 2>/dev/null | sed -n '/"queue"/,/"notes"/p' | cut -c1-170
