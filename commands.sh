#1 +60+a
#th2-pq5r-dot-data-rebuild-prep-20261201-a02
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1
date -u
hostname
out=/mnt/local/_outputs/deep-llms_th2
src=$out/dot_rebuild_src_20261201_a02
prep=$out/dot_rebuild_prep_20261201_a02
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
if [ -e "$src" ] || [ -e "$prep" ]; then echo REBUILD_ALREADY_LAUNCHED; cat "$prep"/*/status.json 2>/dev/null || true; exit 0; fi
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
df -h /mnt/local | tail -1
mkdir -p "$src" "$prep/e2" "$prep/e2x"
cp -r efficient_llm scripts eval resources docs "$src/"
(cd "$src" && find efficient_llm scripts eval resources -type f \( -name '*.py' -o -name '*.json' \) | sort | xargs sha256sum > "$prep/src.sha256")
wc -l "$prep/src.sha256"
cat > "$prep/wait_inputs.py" <<'PYEOF'
import json, sys, time
from pathlib import Path


def resolve(path):  # same rule as scripts/node_dot_data_prep.resolve (a file, or the one file in a directory)
    path = Path(path)
    if path.is_file():
        return path
    if path.is_dir():
        files = [q for q in path.iterdir() if q.is_file()]
        if len(files) == 1:
            return files[0]
        raise ValueError(path)
    raise FileNotFoundError(path)


root, downstream = Path(sys.argv[1]), sys.argv[2:]
recipe = json.loads(Path('resources/a2_corpora_30b_20261029.json').read_text())
want = {root/f"raw/dclm/{s['index']:05d}.parquet": s['bytes'] for s in recipe['corpora']['dclm']['files'][:50]}
deadline = time.time() + 4 * 3600
while True:
    missing = []
    for p, size in want.items():
        try:
            if resolve(p).stat().st_size != size:
                missing.append(p.name)
        except (FileNotFoundError, ValueError):
            missing.append(p.name)
    for name in recipe['tokenizer_files']:
        try:
            resolve(root/'tokenizer'/name)
        except (FileNotFoundError, ValueError):
            missing.append(name)
    for d in downstream:
        try:
            resolve(d)
        except (FileNotFoundError, ValueError):
            missing.append(d)
    print(time.strftime('%H:%M:%S'), 'missing', len(missing), missing[:3], flush=True)
    if not missing:
        break
    if time.time() > deadline:
        raise SystemExit('INPUTS_TIMEOUT')
    time.sleep(60)
time.sleep(60)
print('INPUTS_READY', flush=True)
PYEOF
cmd="python3 -u $prep/wait_inputs.py $data /mnt/local/_data/deep-llms_th2/dot_data_20261128/downstream/Rowan--hellaswag/data/test-00000-of-00001.parquet /mnt/local/_data/deep-llms_th2/dot_data_20261128/downstream/Rowan--hellaswag/data/train-00000-of-00001.parquet /mnt/local/_data/deep-llms_th2/dot_data_20261128/downstream/Rowan--hellaswag/data/validation-00000-of-00001.parquet /mnt/local/_data/deep-llms_th2/dot_data_20261128/downstream/baber--piqa/piqa_test.parquet /mnt/local/_data/deep-llms_th2/dot_data_20261128/downstream/baber--piqa/piqa_train.parquet /mnt/local/_data/deep-llms_th2/dot_data_20261128/downstream/baber--piqa/piqa_validation.parquet /mnt/local/_data/deep-llms_th2/dot_data_20261128/downstream/allenai--ai2_arc/ARC-Easy/test-00000-of-00001.parquet /mnt/local/_data/deep-llms_th2/dot_data_20261128/downstream/allenai--ai2_arc/ARC-Easy/train-00000-of-00001.parquet /mnt/local/_data/deep-llms_th2/dot_data_20261128/downstream/allenai--ai2_arc/ARC-Easy/validation-00000-of-00001.parquet /mnt/local/_data/deep-llms_th2/dot_data_20261128/downstream/EleutherAI--lambada_openai/default/test/default.parquet  > $prep/wait.log 2>&1 && for i in \$(seq 1 240); do $PY -c \"import torch, numpy, pyarrow, tokenizers, transformers\" 2>/dev/null && /mnt/local/conda-py311/envs/eval/bin/python3.11 -c \"import lm_eval\" 2>/dev/null && break; sleep 60; done && echo ENV_READY >> $prep/wait.log && OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false $PY -u scripts/node_dot_data_prep.py --root $data --out $prep/e2 --workers 24 --python $PY > $prep/e2/driver.log 2>&1 && OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false $PY -u scripts/node_dot_e2x_prep.py --root $data --out $prep/e2x --workers 24 --python $PY > $prep/e2x/driver.log 2>&1; echo REBUILD_EXIT \$? > $prep/exit.txt"
tmux new-session -d -s dotrebuild20261201b -c "$src" "bash -c '$cmd'"
tmux set-option -w -t dotrebuild20261201b remain-on-exit on
echo LAUNCHED_TMUX dotrebuild20261201b
sleep 45
tmux ls 2>/dev/null || true
tail -3 "$prep/wait.log" 2>/dev/null || echo NO_WAIT_LOG_YET
