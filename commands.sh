#1 +240+a
#th2-gepj-moe-dispatch-check-20261215-a01
date -u
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
CUDA_VISIBLE_DEVICES=7 PYTHONDONTWRITEBYTECODE=1 timeout 900 /mnt/local/conda-py311/envs/a2_env/bin/python3.11 -W ignore scripts/moe_dispatch_check.py --n 16384 2>&1 | tail -20
date -u
