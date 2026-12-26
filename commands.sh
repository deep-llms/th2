#1 +40+a
#th2-wbpa-dot-r18check-20261226-p01
printf 'READ-ONLY: did the R18 launch finish (Cap2 s5 hard-freeze eval, three pool submissions)? pool status, GPU memory; no process is touched\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
grep -v Warning $O/dot_cap2s5hf_20261226/log.txt 2>/dev/null | grep -E "NLL|DONE|Error" 
ls $O/dot_wbpa_r18_20261226 2>/dev/null | head; tail -n 3 $O/dot_wbpa_r18_20261226/supervisor.log 2>/dev/null | cut -c1-200
"$PY" $O/dot_pool_20261223/src/scripts/node_gpu_pool.py status --pool $O/dot_pool_20261223/state 2>/dev/null | sed -n '/"queue"/,/"notes"/p' | sed 's/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_//g' | cut -c1-140
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
