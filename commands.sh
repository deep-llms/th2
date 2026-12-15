#1 +30+a
#th2-gepj-probe-rows-20261215-a01
date -u
R=/mnt/local/_data/deep-llms_th2/dot_data_20261128/norm/local_rows_e2x
ls -la $R | head -20
/mnt/local/conda-py311/envs/a2_env/bin/python3.11 -c "
import json, numpy as np, sys
R=sys.argv[1]; m=json.load(open(R+'/manifest.json'))
print({k: v for k, v in m.items() if k != 'files'})
tot = 0
for n in m['files']:
    a = np.load(R+'/'+n+'.npy', mmap_mode='r'); print(n, a.shape)
" $R
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
tmux ls 2>&1 | tail -4
