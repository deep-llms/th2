#1 +40+a
#th2-gepj-a2-level1-probe-20261213-a02
set -uo pipefail
printf 'A2_LEVEL1_PROBE_2 (reads the wc69 backup; writes only into a new output dir; never signals a process)\n'
date -u
B=/mnt/local/_backup/deep-llms_th2/wc69-bak
O=/mnt/local/_outputs/deep-llms_th2/a2_level1_20261213
ls -1 "$B" | head -80
F=$B/wc69-a2-family-f11-20261111-a01/results/a2_family_20261107/f11
printf '== calibration dirs: '; ls -1 "$F/calibration" | wc -l
M=$F/calibration/opensci-dclm-P300
python3 - "$M" <<'PY'
import json, sys
for n in ('result.json', 'final.json', 'tuning.json'):
    d = json.load(open(sys.argv[1] + '/' + n))
    def walk(x, pre='', depth=0):
        if depth > 4: return
        if isinstance(x, dict):
            for k, v in list(x.items())[:12]:
                if isinstance(v, (dict, list)): print(pre + str(k) + ':'); walk(v, pre + '  ', depth + 1)
                else: print(pre + str(k) + ': ' + json.dumps(v)[:160])
        elif isinstance(x, list):
            print(pre + f'[list len {len(x)}] first: ' + json.dumps(x[0])[:160] if x else pre + '[]')
            if x and isinstance(x[0], (dict, list)): walk(x[0], pre + '  ', depth + 1)
    print('=====', n); walk(d)
PY
printf '== large data files in the backup (> 50 MB, not weights)\n'
timeout 900 find "$B" -type f -size +50M \( -name '*.bin' -o -name '*.npy' -o -name '*.starts' -o -name '*.idx' -o -name '*.u16' -o -name '*.u32' -o -name '*.arrow' -o -name '*.parquet' \) -printf '%s %p\n' 2>/dev/null | grep -v -E 'safetensors|\.pt$' | head -60
printf '== manifests mentioning final / culturax\n'
timeout 600 find "$B" -maxdepth 8 -type d \( -iname '*inputs*' -o -iname '*culturax*' -o -iname 'packed' -o -iname 'shuffle2030' \) -printf '%p\n' 2>/dev/null | head -30
mkdir -p "$O" && test ! -e "$O/f11_calibration.tar.gz" && (cd "$F" && tar -czf "$O/f11_calibration.tar.gz" calibration calibration.json report_complete.json) && ls -la "$O" && sha256sum "$O/f11_calibration.tar.gz"
printf 'PROBE2_DONE\n'
