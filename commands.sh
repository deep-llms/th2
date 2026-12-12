#1 +60+a
#th2-gepj-dot-l202-bundle-split-20261212-a01
set -uo pipefail
printf 'L202 RESULT BUNDLE SPLIT a01 (reads the finished batch bundle, writes byte-split copies under the batch out dir only; never signals a process)\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l202_20261211
ls -la "$out" | grep -iE "results|tar|terminal" || true
f=$out/gepj_l202_results.tar.gz
test -f "$f" || { echo NO_BUNDLE; ls "$out"; exit 0; }
sha256sum "$f"
dst=$out/split_a01
test -e "$dst" && { echo SPLIT_EXISTS; ls -la "$dst"; sha256sum "$dst"/*; exit 0; }
mkdir -p "$dst" && split -b 18m -d -a 2 "$f" "$dst/part_" && ls -la "$dst" && sha256sum "$dst"/*
