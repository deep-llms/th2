"""L202 offline (i): loss spikes at high LR - do DOT's entry / exit translators remove the loss jumps that the dense GPT8
shows at high learning rates? Reads every held-out calibration curve (validation NLL every 512 steps, at the model's
native depth) under the given roots and reports, per (family, width, LR), over seeds:
  * max_rise: the largest rise of the curve above its running minimum during the constant-LR half of training
  * n_jumps:  the number of evaluations whose NLL is more than `--jump` above the previous evaluation (first half)
  * final:    the last NLL of the curve
Only families whose native depth is r = 1 are used for DOT (our DotPair arms), so a curve never mixes in a broken r = 2
readout of a never-looping model.
  python -I scripts/loss_spike_survey.py --roots temp [--jump 0.02] [--out docs/results/loss_spikes.json]
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


def family(arm):
    if arm.startswith('parcae_gpt8_') and not any(t in arm for t in ('tout', 'skips', 'nove')):
        return 'GPT8'
    if arm.startswith('parcae_gpt12_'):
        return 'GPT12'
    if arm.startswith('dotpair_') and '_parsched_' in arm and '_p1c6c1_' in arm:
        tags = set(arm.split('_parsched_')[1].split('_')) - {'szinit', 'd1536', 'd2048', 'eqw2', 'eqt', 'eqtok'}
        if not tags:  # the plain recipe only (no variant tag)
            return 'DOT dense (p1=1.0)' if '_p1q100_' in arm else 'DOT looped (p1=0.5)'
    return None


def width(arm):
    m = re.search(r'_d(1536|2048)_', arm + '_')
    return int(m.group(1)) if m else 768


def lr(arm):
    m = re.search(r'_lr(\d+)e(\d)', arm)
    if not m:
        return None
    return int(m.group(1)) * 10. ** -int(m.group(2))  # lr14e4 = 14e-4, lr4e3 = 4e-3, lr113e4 = 1.13e-2


def metrics(path, jump):
    pts = [json.loads(line) for line in open(path) if line.strip()]
    pts = [(p['step'], p['nll']) for p in pts if p.get('step', 0) > 0]
    if len(pts) < 8:
        return None
    half = pts[-1][0] / 2
    first = [v for s, v in pts if s <= half]
    run_min, max_rise, n_jumps = first[0], 0., 0
    for i, v in enumerate(first):
        max_rise = max(max_rise, v - run_min)
        run_min = min(run_min, v)
        if i and v - first[i - 1] > jump:
            n_jumps += 1
    return dict(max_rise=max_rise, n_jumps=n_jumps, final=pts[-1][1], steps=pts[-1][0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--roots', nargs='+', type=Path, required=True)
    p.add_argument('--jump', type=float, default=0.02)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    seen, rows = set(), defaultdict(list)
    for root in a.roots:
        for f in sorted(root.rglob('calibration.jsonl')):
            arm, seed = f.parent.name, f.parent.parent.name
            fam = family(arm)
            if fam is None or lr(arm) is None or (arm, seed) in seen:
                continue
            if '2x' in arm or '_4x' in arm:  # equal-time 1x runs only
                continue
            m = metrics(f, a.jump)
            if m is None:
                continue
            seen.add((arm, seed))
            rows[(fam, width(arm), lr(arm))].append(dict(m, arm=arm, seed=seed))
    out = []
    for (fam, w, l), rs in sorted(rows.items()):
        n = len(rs)
        out.append(dict(family=fam, width=w, lr=l, seeds=n,
                        max_rise=sum(r['max_rise'] for r in rs) / n, worst_rise=max(r['max_rise'] for r in rs),
                        n_jumps=sum(r['n_jumps'] for r in rs) / n, final=sum(r['final'] for r in rs) / n))
        o = out[-1]
        print(f"{fam:22s} d{w:<5d} lr {l:.2e}  seeds {n}  max_rise {o['max_rise']:.4f} (worst {o['worst_rise']:.4f})"
              f"  jumps {o['n_jumps']:.1f}  final {o['final']:.4f}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
