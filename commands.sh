#1 +240+a
#th2-gepj-env-check-and-data-rebuild-20261202-a01
set -uo pipefail
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
export PYTORCH_NVML_BASED_CUDA_CHECK=1
date -u
hostname
nproc
free -g | head -2
df -h /mnt/local | tail -1
ls /mnt/local/conda-py311/envs/ 2>&1
printf '== READ-ONLY GPU INSPECTION (never signals a process)\n'
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
ins=/mnt/local/_outputs/deep-llms_th2/dot_inspect_20261202_gepj
mkdir -p "$ins"
test -e "$ins/inspection-a01.json" || /mnt/local/conda-py311/envs/a2_env/bin/python3.11 scripts/node_gpu_inspect.py "$ins/inspection-a01.json"
sha256sum "$ins/inspection-a01.json" && cat "$ins/inspection-a01.json"; echo
ls -la /mnt/local/_gpu_guard/ 2>&1
sha256sum /tmp/llm_pretrain_burn.py /mnt/local/_gpu_guard/gpu_guard.sh /mnt/local/_gpu_guard/polite_burn.py resources/llm_pretrain_burn.py 2>&1
ps -eo pid,ppid,lstart,args | grep -E "burn|guard" | grep -v grep | cut -c1-200
printf '== DATA REBUILD (CPU only)\n'
out=/mnt/local/_outputs/deep-llms_th2
src=$out/dot_rebuild_src_20261202_gepj_a01
prep=$out/dot_rebuild_prep_20261202_gepj_a01
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
if [ -e "$src" ] || [ -e "$prep" ]; then
  echo REBUILD_ALREADY_LAUNCHED; cat "$prep"/*/status.json 2>/dev/null || true
else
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
tmux new-session -d -s dotrebuild20261202 -c "$src" "bash -c '$cmd'"
tmux set-option -w -t dotrebuild20261202 remain-on-exit on
echo LAUNCHED_TMUX dotrebuild20261202
fi
printf '== ENV CHECK (CPU only: pip check, pinned versions, imports, NVML CUDA check, official-code parity)\n'
TASK_RC=0
for TASK_ENV in a2_env eval ouro_env mor_env; do
  TASK_PYTHON="/mnt/local/conda-py311/envs/$TASK_ENV/bin/python3.11"
  if ! test -x "$TASK_PYTHON"; then printf 'MISSING_INTERPRETER %s\n' "$TASK_PYTHON"; TASK_RC=1; continue; fi
  "$TASK_PYTHON" -m pip check >/dev/null 2>&1 && echo "PIP_CHECK_OK $TASK_ENV" || { echo "PIP_CHECK_ISSUES $TASK_ENV"; "$TASK_PYTHON" -m pip check 2>&1 | head -5; }
  if ! "$TASK_PYTHON" - "$TASK_ENV" <<'PYVERIFY'
import hashlib, importlib, importlib.metadata as md, json, socket, sys
from pathlib import Path
from packaging.requirements import Requirement
name=sys.argv[1]
p=Path('envs')/(name+'.txt')
result={'env':name,'python':sys.version.split()[0],'recipe_sha256':hashlib.sha256(p.read_bytes()).hexdigest()[:12],'packages':{},'errors':[]}
for line in p.read_text().splitlines():
    if not line.strip() or line.startswith('#'): continue
    req=Requirement(line)
    try:
        version=md.version(req.name); result['packages'][req.name]=version
        if req.specifier and not req.specifier.contains(version): result['errors'].append(f'{req.name}: {version} violates {req.specifier}')
    except Exception as e: result['errors'].append(f'{req.name}: {e}')
mods=['torch','transformers','datasets','numpy','safetensors','pyarrow','zstandard']
mods+={'a2_env':['tokenizers','accelerate','matplotlib','huggingface_hub'],'eval':['tokenizers','lm_eval'],
       'ouro_env':['accelerate'],'mor_env':['accelerate','omegaconf','hydra']}[name]
for module in mods:
    try: importlib.import_module(module)
    except Exception as e: result['errors'].append(f'import {module}: {type(e).__name__}: {e}')
try:
    import torch
    result['torch_cuda_build']=torch.version.cuda
    result['nvml_gpu_count']=torch.cuda.device_count()
except Exception as e: result['errors'].append(f'CUDA detection: {e}')
result['status']='PASS' if not result['errors'] else 'FAIL'
print('ENV_RESULT '+json.dumps(result,sort_keys=True),flush=True)
sys.exit(bool(result['errors']))
PYVERIFY
  then TASK_RC=1; fi
done
for pair in a2_env:huginn ouro_env:ouro mor_env:mor; do
  "/mnt/local/conda-py311/envs/${pair%%:*}/bin/python3.11" -W ignore scripts/official_code_check.py "${pair##*:}" 2>/dev/null | grep OFFICIAL_CODE_CHECK || TASK_RC=1
done
printf 'ENV_CHECK_EXIT=%s\n' "$TASK_RC"
sleep 20
tmux ls 2>/dev/null || true
tail -3 "$prep/wait.log" 2>/dev/null || echo NO_WAIT_LOG_YET
