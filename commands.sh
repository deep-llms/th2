#1 +60+a
#th2-wbpa-dot-l258-depthctl-20261221-a01
set -euo pipefail
date -u
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l258_20261220
dc=$out/depth_control_20261221
if [ -e "$dc" ]; then echo DEPTHCTL_ALREADY; ls "$dc"; exit 0; fi
mkdir -p "$dc/src"
cp -r efficient_llm scripts "$dc/src/"
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
data=/mnt/local/_data/deep-llms_th2/dot_data_20261128
A=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_r32b8_eqw2
test -s "$out/run/s4/$A/terminal.pt" && test -s "$out/run/s5/$A/terminal.pt" && test -s "$out/run/s6/$A/terminal.pt"
cmd="cd $dc/src && for s in 4 5 6; do for w in 2 8; do CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 nice -n 19 $PY -I scripts/dot_depth_control_probe.py --rows $data/norm/local_rows_e2x --ckpt $out/run/s\$s/$A/terminal.pt --arm $A --seed \$s --window \$w --out $dc/depth_control.jsonl > $dc/s\${s}_w\${w}.log 2>&1; done; done; date -u > $dc/done.txt"
tmux new-session -d -s depthctl_20261221 "$cmd"
echo LAUNCHED_DEPTHCTL
sleep 45
tail -n 3 "$dc/s4_w2.log" 2>/dev/null || true
tmux ls 2>/dev/null | grep depthctl || true
