#1 +60+a
#th2-wbpa-dot-token-nll-pack-20261224-a01
set -uo pipefail
printf 'CPU-ONLY PACK of the per-token NLL arrays (never signals a process; writes only token_nll_pack_a01.tar.gz)\n'
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_token_nll_20261224
tail -n 2 "$out"/log*.txt | cut -c1-140
cd "$out"
if ls s*/token_nll.json >/dev/null 2>&1; then
  tar czf token_nll_pack_a01.tar.gz s*/token_nll.json s*/tokens_nll_r*.npy && ls -la token_nll_pack_a01.tar.gz && sha256sum token_nll_pack_a01.tar.gz && ls s*/token_nll.json
fi
