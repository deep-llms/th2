#1 +60+a
#th2-o35g-dot-r37prep-20261229-a02
printf 'o35g (council R37, all three agree): CPU-only data preparation for the code / math continued training - splits by family, decontamination against every evaluation set (13-gram, NUM skeleton, arithmetic expressions, CRUXEval code windows / token 12-grams / AST), packing into 512-token rows (scripts/r37_prep.py); nice 10, 32 workers; a02: downloads are directory-wrapped (resolve the file inside), own tmux; touches no GPU and no running job\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
R36=/mnt/local/_data/deep-llms_th2/dot_r36_data_20261229
out=/mnt/local/_data/deep-llms_th2/dot_r37_data_20261229
src=$O/dot_o35g_r37prep_20261229/src
if [ -e "$out/manifest.json" ] || tmux has-session -t dot_r37prep 2>/dev/null; then echo ALREADY_DONE_OR_RUNNING; tail -5 $O/dot_o35g_r37prep_20261229/r37prep.log; exit 0; fi
mv $O/dot_o35g_r37prep_20261229/r37prep.log $O/dot_o35g_r37prep_20261229/r37prep_a01_failed.log 2>/dev/null
mkdir -p "$src" "$out"
cp -r efficient_llm scripts eval resources run_experiments.py docs "$src/" 2>/dev/null; grep -q "def resolve" "$src/scripts/r37_prep.py" || { echo OLD_SRC_A02; exit 0; }
grep -q "def prune_boiler" "$src/scripts/r37_prep.py" || { echo OLD_SRC; exit 0; }
nproc; free -g | head -2
tmux new-session -d -s dot_r37prep -c "$src" "OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false nice -n 10 $PY -u scripts/r37_prep.py --root $R36 --requests $data/downstream/requests.json --math-requests resources/downstream_math_20261216/requests_math.json.gz --rows $data/norm/local_rows_e2x --tokenizer $data/tokenizer/tokenizer.json --out $out --workers 32 > $O/dot_o35g_r37prep_20261229/r37prep.log 2>&1; echo PREP_EXIT \$? >> $O/dot_o35g_r37prep_20261229/r37prep.log"
sleep 45
tail -5 $O/dot_o35g_r37prep_20261229/r37prep.log
tmux ls | grep -E "dot_r3"
