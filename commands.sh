#1 +30+a
#th2-gepj-dot-l232-cancel-nonstandard-20261214-a01
set -uo pipefail
printf 'L232 CANCEL NOT-YET-STARTED NON-STANDARD FITS (user 14 Dec: standard MoE only): pre-create their qualification dirs with CANCELLED.txt so each fails at once; no process is signalled\n'
date -u
base=/mnt/local/_outputs/deep-llms_th2/dot_gepj_l232_20261214/run
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
cat "$base/jobs.json" | python3 -c "import json,sys;j=json.load(sys.stdin);print('RUNNING', j['running']);print('PENDING', j['pending'])" | sed "s/$P//g" | cut -c1-900
for sa in 5:smoeB8 6:smoeB8 4:smoeE8 5:smoeE8 6:smoeE8 4:smoeC16 5:smoeC16 6:smoeC16; do
  s=${sa%%:*}; a=${P}${sa#*:}_eqw2
  q="$base/s$s/qualification-$a"; r="$base/s$s/$a"
  if [ -e "$q" ] || [ -e "$r" ]; then echo "ALREADY_STARTED s$s ${sa#*:} (left alone)"; continue; fi
  if python3 -c "import json,sys;j=json.load(open(sys.argv[1]));sys.exit(0 if sys.argv[2] in j['pending'] else 1)" "$base/jobs.json" "s$s/$a"; then
    mkdir -p "$q" && printf 'cancelled before start (user 14 Dec: standard MoE only)\n' > "$q/CANCELLED.txt" && echo "CANCELLED s$s ${sa#*:}"
  else
    echo "NOT_PENDING s$s ${sa#*:} (left alone)"
  fi
done
printf 'DONE\n'
