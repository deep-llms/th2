#1 +30+a
#th2-gepj-cancel-pending-l122-20261202-a01
set -uo pipefail
printf 'CANCEL_PENDING_L122 (user, 2 Dec: replace the (2,4,2) gate arms by the (1,6,1) ones in the next batch). No process is signalled:\n'
printf 'a pending fit whose qualification dir already exists fails at once (FileExistsError in qualify, before any model or GPU work)\n'
date -u
base=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l126_l125_20261202/run
python3 - "$base" <<'PY'
import json, sys, time
from pathlib import Path
base = Path(sys.argv[1])
state = json.loads((base/'jobs.json').read_text())
pending = set(state['pending'])
gates = ('_wesg_tbp_', '_wesgc_tbp_', '_wesgl_tbp_')
for key in sorted(pending):
    seed, arm = key.split('/', 1)
    if not any(g in arm for g in gates) or not arm.startswith('dotpair_c4_p2c2_'):
        continue
    q = base/seed/f'qualification-{arm}'
    if q.exists() or (base/seed/arm).exists():
        print('SKIP_STARTED', key)
        continue
    q.mkdir(parents=True)
    (q/'CANCELLED.txt').write_text(f'cancelled before start by the user (2 Dec), replaced by L131 on (1,6,1); {time.time()}\n')
    print('CANCELLED', key)
print('running', state.get('running'))
print('pending left', len(pending))
PY
tail -n 3 /mnt/local/_outputs/deep-llms_th2/dot_gepj_l126_l125_20261202/supervisor.log | cut -c1-160
