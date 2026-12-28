#1 +30+a
#th2-o35g-dot-r34flips-20261228-a01
printf 'o35g CPU-only read (council R34, Codex 11): per-quad flips of the PTA carry28 controls (off / freeze 4 / mean) against the normal read at R2-R8 from post_eval.json quadbits (scripts/r34_carry_flips.py), the PTA theta / kappa size per core block from the carry checkpoints, and PTA DCLM progress; never signals a process\n'
date -u
O=/mnt/local/_outputs/deep-llms_th2
PY=/mnt/local/conda-py311/envs/a2_env/bin/python3.11
P=dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_
p=$O/dot_o35g_r34pta_20261228; cpo=$O/dot_o35g_r34carrypost_20261228
cp scripts/r34_carry_flips.py $cpo/src/scripts/
(cd $cpo/src && $PY -I scripts/r34_carry_flips.py $cpo/pta_s4 $cpo/pta_s5 $cpo/pta_s6)
(cd $cpo/src && CUDA_VISIBLE_DEVICES= $PY -I -c "
import torch
for s in (4, 5, 6):
    st = torch.load('$p/carry/pta_s%d/terminal.pt' % s, map_location='cpu', weights_only=False)['model']
    ks = [k for k in st if k.endswith('pta_theta')]
    out = []
    for k in ks:
        kap = 1.5 * torch.tanh(st[k].float())
        out.append('%s |k| mean %.4f max %.4f pos %.2f' % (k.split('.mlp')[0], kap.abs().mean(), kap.abs().max(), (kap > 0).float().mean()))
    print('s%d: ' % s + ' ; '.join(out))
")
echo "== PTA progress"; for f in $p/run/s*/*/progress.json; do echo "$(echo $f | sed "s|$p/run/||; s|$P||") $(tr -d '\n ' < $f | cut -c1-150)"; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
