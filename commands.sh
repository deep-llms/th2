#1 +20+a
#th2-wbpa-dot-l257-verify-20261220-a01
out=/mnt/local/_outputs/deep-llms_th2/dot_wbpa_l257_20261220
date -u
sha256sum $out/src/efficient_llm/warm_order/dot_recurrent.py $out/src/efficient_llm/warm_order/loop_screen.py
grep -c "_tap_at" $out/src/efficient_llm/warm_order/dot_recurrent.py
grep -n "tr_m4b1_sc_eqw2" $out/src/efficient_llm/warm_order/loop_screen.py | head -3
for s in 4 5 6; do d=$out/run/s$s/dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_m4b1_sc_eqw2; ls $d | head -20; python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(d.get('step'),d.get('train_seconds'),d.get('binding'))" $d/summary.json; done
