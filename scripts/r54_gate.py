"""R54: apply the registered R52 NLL gates (temp/council/R52/decision.md) to the wca_eval results of s4 and s5 and list
the arms whose s6 should be trained (council R54, Codex: A1 passes -> A0 + A1; A2 passes -> A0 + A1 + A2; F passes ->
A0 + A2 + A3'; nothing passes -> nothing). Downstream (3-task) is judged separately later, not here.

Per seed, with L_0 = A0, path p = 135 for A1 / A2 and 315 for A3':
  c6   L_X(6)  <= L_0(6)  + 0.002          c12  L_X(12) <= L_0(12) + 0.002
  cd   d = L_0(6) - L_0(12) >= 0.005
  c65  L_X(9:p) <= L_0(6) - 0.65 d         clam L_X(9:p) <= L_0(6) - lambda_X d - 0.005 (lambda from r54_latency)
  A2 also: L_A1(9:135) - L_A2(9:135) >= 0.005
  F (A3'): L_A2(9:135) - L_A3'(9:315) >= 0.004 and L_A3'(9:135) - L_A3'(9:315) >= 0.5 (L_A2(9:135) - L_A3'(9:315))
An arm passes when every condition holds on both seeds.

  python scripts/r54_gate.py --ev EVDIR --latency LAT.json --prefix P0 --out GATE.json   (prints 'S6_ARMS a0 a1 ...')
"""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ev', type=Path, required=True)
    p.add_argument('--latency', type=Path, required=True)
    p.add_argument('--prefix', required=True)
    p.add_argument('--seeds', nargs='+', type=int, default=[4, 5])
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    lat = json.loads(a.latency.read_text())['arms']
    lam = {k: lat[f'{a.prefix}wca_{k}_eqw2']['lam'] for k in ('a1', 'a2', 'a3p')}  # vs A0's t6 / t12 (R54 03 / 04)
    lam_ok = {k: bool(lat[f'{a.prefix}wca_{k}_eqw2'].get('lam_valid', False)) for k in lam}  # t_A0(6) < t_X(9) < t_A0(12)
    rep, ok = {'lambda': lam, 'lambda_valid': lam_ok, 'seeds': {}}, {'a1': True, 'a2': True, 'F': True}
    for s in a.seeds:
        L = {k: json.loads((a.ev / f'wca_s{s}_{k}.json').read_text())['meas'] for k in ('a0', 'a1', 'a2', 'a3p')}
        L0_6, L0_12 = L['a0']['6'], L['a0']['12']
        d = L0_6 - L0_12
        seed_rep = dict(L0_6=L0_6, L0_12=L0_12, d=d)

        def s_conds(k, pth):
            x9 = L[k][f'9:{pth}']
            return dict(c6=L[k]['6'] <= L0_6 + .002, c12=L[k]['12'] <= L0_12 + .002, cd=d >= .005,
                        c65=x9 <= L0_6 - .65 * d, clam=lam_ok[k] and x9 <= L0_6 - lam[k] * d - .005,
                        L6=L[k]['6'], L12=L[k]['12'], L9=x9, frac_of_d=(L0_6 - x9) / d if d else None)
        c1, c2, c3 = s_conds('a1', '135'), s_conds('a2', '135'), s_conds('a3p', '315')
        c2['codec'] = L['a1']['9:135'] - L['a2']['9:135'] >= .005
        win = L['a2']['9:135'] - L['a3p']['9:315']
        c3['beats_a2'] = win >= .004
        c3['force135_loses_half'] = L['a3p']['9:135'] - L['a3p']['9:315'] >= .5 * win
        c3['win_vs_a2'], c3['a3p_135'] = win, L['a3p']['9:135']
        seed_rep.update(a1=c1, a2=c2, a3p=c3)
        keys = ('c6', 'c12', 'cd', 'c65', 'clam')
        ok['a1'] &= all(c1[x] for x in keys)
        ok['a2'] &= all(c2[x] for x in keys + ('codec',))
        ok['F'] &= all(c3[x] for x in keys + ('beats_a2', 'force135_loses_half'))
        rep['seeds'][s] = seed_rep
    arms = set()
    if ok['a1']:
        arms |= {'a0', 'a1'}
    if ok['a2']:
        arms |= {'a0', 'a1', 'a2'}
    if ok['F']:
        arms |= {'a0', 'a2', 'a3p'}
    order = [k for k in ('a0', 'a1', 'a2', 'a3p') if k in arms]
    rep.update(pass_=ok, s6_arms=order)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1, default=str) + '\n')
    print(json.dumps(dict(pass_=ok, lam=lam), default=str))
    print('S6_ARMS', ' '.join(order))


if __name__ == '__main__':
    main()
