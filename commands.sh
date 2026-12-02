#1 +30+a
#th2-gepj-stage2-cancel-nongate-20261203-a01
set -uo pipefail
printf 'CANCEL_PENDING_NONGATE (user, 3 Dec: trim stage 2 to the state gates; DOT vs Parcae moves to Parcae'"'"'s own recipe in the next batch). No process is signalled:\n'
printf 'a pending fit whose qualification dir already exists fails at once (FileExistsError in qualify, before any model or GPU work)\n'
date -u
base=/mnt/local/_outputs/deep-llms_th2/dot_gepj_stage2_20261203/run
python3 - "$base" <<'PY'
import json, sys, time
from pathlib import Path
base = Path(sys.argv[1])
state = json.loads((base/'jobs.json').read_text())
pending = set(state['pending'])
gates = ('_wesg_tbp_', '_wesgc_tbp_', '_wesgl_tbp_')
for key in sorted(pending):
    seed, arm = key.split('/', 1)
    if any(g in arm for g in gates):
        print('KEEP', key)
        continue
    q = base/seed/f'qualification-{arm}'
    if q.exists() or (base/seed/arm).exists():
        print('SKIP_STARTED', key)
        continue
    q.mkdir(parents=True)
    (q/'CANCELLED.txt').write_text(f'cancelled before start by the user (3 Dec): stage 2 trimmed to the state gates; {time.time()}\n')
    print('CANCELLED', key)
print('running', state.get('running'))
print('pending', len(pending))
PY
tail -n 3 /mnt/local/_outputs/deep-llms_th2/dot_gepj_stage2_20261203/supervisor.log | cut -c1-160
