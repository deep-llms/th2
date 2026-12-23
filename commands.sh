#1 +20+a
#th2-wbpa-dot-l275-srccheck-20261223-a01
set -uo pipefail
printf 'READ-ONLY: hashes of the source the running L275 jobs use\n'
date -u
cd /mnt/local/_outputs/deep-llms_th2/dot_wbpa_l275_20261223/src && sha256sum efficient_llm/warm_order/dot_recurrent.py efficient_llm/warm_order/full_methods.py efficient_llm/warm_order/loop_screen.py
