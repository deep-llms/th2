#1 +45+a
#th2-gepj-dot-l142b-diag-20261204-a01
set -uo pipefail
printf 'READ_ONLY_GEPJ_DIAG (never signals a process)\n'
date -u
base=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l142b_20261204/run
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
for a in swl_prior swl_prior_noa; do
  printf '== %s\n' "$a"
  tail -n 45 "$base/logs/fit-s0-$a.log" 2>&1 | cut -c1-300
done
ls "$base/s0/" 2>&1
for d in "$base"/s0/qualification-*; do printf '%s ' "${d##*/}"; ls "$d" 2>&1 | tr '\n' ' '; printf '\n'; done
"$PY" -c "import torch, sys; print('torch', torch.__version__, sys.version.split()[0])"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
