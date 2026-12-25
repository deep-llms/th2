"""G5 SN-BP2 gradient check (Codex's gate, 25 Dec): on a finished plain fit, the same batches and the same depth R, only
the final loss L_R; three gradients - full backprop through all R passes (G_full), truncated backprop 2 (G_2) and SN-BP2
(G_SN). With D = G_full - G_2 and C = G_SN - G_2, the share of the truncation error removed is
    I = 1 - |D - C|^2 / |D|^2 = (2 <D, C> - |C|^2) / |D|^2        (1: all, 0: none, < 0: worse)
reported per parameter group (core blocks, T_in, prelude) and R, with cos(G_2, G_full) and cos(G_SN, G_full).
Gate: run the SN-BP2 job if I over R in {3, 5, 8} (mean, core) >= 0.05 and consistent; else replace it by G6.
  python scripts/node_snbp_check.py --rows ROWS --run RUN_DIR --seed 4 --device cuda --output OUT
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--rows', required=True)
    p.add_argument('--run', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--depths', type=int, nargs='+', default=[3, 5, 8])
    p.add_argument('--batches', type=int, default=16)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--device', default='cuda')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    import torch
    import scripts.loop_screen_study as loop
    from efficient_llm.warm_order.loop_screen import config_for, native_path
    from scripts.local_screen import load
    arm_sn, arm_e3 = P + 'tr_m4b2_snbp_eqtx_2x', P + 'tr_m4b2_eqtx_2x'
    rows, ids, _ = load(Path(a.rows))
    cal = ids['calibration'][:a.batches * a.batch]
    m = loop.build(config_for(arm_sn), arm_sn, a.device, a.seed)
    state = torch.load(Path(a.run) / 'terminal.pt', map_location=a.device, weights_only=False)
    if state.get('arm') not in (None, arm_e3):
        raise SystemExit(f"checkpoint is {state.get('arm')}")
    m.load_state_dict(state['model'])
    del state
    path = native_path(arm_sn)
    m.train()
    groups = {'core': [p_ for b in (m.blocks[1], m.blocks[2], *m.core_extra) for p_ in b.parameters()],
              'tin': list(m.translators[0].parameters()),
              'prelude': list(m.blocks[0].parameters())}
    sn_cfg = m.f['snbp']
    out = {}
    for R in a.depths:
        acc = {}
        for mode in ('full', 'bp2', 'sn'):
            m.zero_grad(set_to_none=True)
            if mode == 'sn':
                m.f['snbp'] = sn_cfg
            else:
                m.f.pop('snbp', None)
            for bi in range(a.batches):
                x = rows.batch(cal[bi * a.batch:(bi + 1) * a.batch], a.device)
                m.train_steps = (0, R) if mode == 'full' else (R - 2, 2)
                with torch.autocast('cuda', dtype=torch.bfloat16) if a.device == 'cuda' else torch.autocast('cpu', enabled=False):
                    loss = m.token_losses(x, path).mean() / a.batches
                loss.backward()
            acc[mode] = {g: torch.cat([(p_.grad if p_.grad is not None else torch.zeros_like(p_)).flatten().float()
                                       for p_ in ps]) for g, ps in groups.items()}
        m.f['snbp'] = sn_cfg
        res = {}
        for g in groups:
            Gf, G2, Gs = acc['full'][g], acc['bp2'][g], acc['sn'][g]
            D, C = Gf - G2, Gs - G2
            dd = float((D * D).sum())
            I = (2 * float((D * C).sum()) - float((C * C).sum())) / max(dd, 1e-30)
            cos = lambda u, v: float((u * v).sum() / (u.norm() * v.norm() + 1e-30))
            res[g] = dict(I=I, cos_bp2_full=cos(G2, Gf), cos_sn_full=cos(Gs, Gf), rel_err_bp2=float(D.norm() / (Gf.norm() + 1e-30)),
                          rel_err_sn=float((Gf - Gs).norm() / (Gf.norm() + 1e-30)))
        out[R] = res
        print('R%d' % R, ' | '.join('%s I %+.3f cos(bp2,full) %.4f cos(sn,full) %.4f' % (
            g, r['I'], r['cos_bp2_full'], r['cos_sn_full']) for g, r in res.items()), flush=True)
    Path(a.output).mkdir(parents=True, exist_ok=True)
    (Path(a.output) / 'snbp_check.json').write_text(json.dumps(out, indent=1))
    mean_core = sum(out[R]['core']['I'] for R in a.depths) / len(a.depths)
    print('SNBP_CHECK core mean I %.3f -> %s' % (mean_core, 'RUN_G5' if mean_core >= 0.05 else 'REPLACE_BY_G6'), flush=True)


if __name__ == '__main__':
    main()
