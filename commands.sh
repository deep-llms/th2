#1 +60+a
#th2-o35g-dot-r41prep-20261229-a01
printf 'o35g (R41 H1 data, CPU only; council R39/10-11 agree to prepare now): the R37 preparation (same splits by family / shard, the same decontamination) with larger train quotas for a from-scratch pretraining mix - all 54 OpenCoder algorithmic files, OPC 650k / FineMath 470k train rows, FineMath 200k documents per train shard; nice 10, 32 workers; touches no GPU and no running job\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
R36=/mnt/local/_data/deep-llms_th2/dot_r36_data_20261229
out=/mnt/local/_data/deep-llms_th2/dot_r41_data_20261229
log=$O/dot_o35g_r41prep_20261229
src=$log/src
if [ -e "$out/manifest.json" ] || tmux has-session -t dot_r41prep 2>/dev/null; then echo ALREADY_DONE_OR_RUNNING; tail -5 $log/r41prep.log; exit 0; fi
mkdir -p "$src" "$out"
cp -r efficient_llm scripts eval resources run_experiments.py docs "$src/" 2>/dev/null; grep -q "quota-opc" "$src/scripts/r37_prep.py" || { echo OLD_SRC; exit 0; }
df -h /mnt/local | tail -1; free -g | head -2
tmux new-session -d -s dot_r41prep -c "$src" "OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 $PY -u scripts/r37_prep.py --root $R36 --requests $data/downstream/requests.json --math-requests resources/downstream_math_20261216/requests_math.json.gz --rows $data/norm/local_rows_e2x --tokenizer $data/tokenizer/tokenizer.json --out $out --workers 32 --opc-files 54 --quota-opc 650000 --quota-finemath 470000 --fm-cap 200000 > $log/r41prep.log 2>&1; echo PREP_EXIT \$? >> $log/r41prep.log"
sleep 45
tail -5 $log/r41prep.log
tmux ls | grep -E "dot_r4"
