#1 +60+a
#th2-wbpa-rebuild-status-20261217-a02
date -u
prep=/mnt/local/_outputs/deep-llms_th2/dot_rebuild_prep_20261217_wbpa_a01
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
tmux ls 2>&1
tail -n 4 $prep/wait.log 2>&1
tail -n 6 $prep/e2/driver.log 2>&1 | cut -c1-200
tail -n 4 $prep/e2x/driver.log 2>&1 | cut -c1-200
cat $prep/exit.txt 2>&1
ls $data $data/norm 2>&1 | head -20
du -sh $data/raw 2>&1
uptime
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>&1 | head -8
sha256sum $data/downstream/requests.json 2>&1; ls $data/norm/local_rows_e2x 2>&1 | head -5
