"""DOT_RESEARCH_IDEAS_20261219.md section 1 on text: does the first-pass calibration transfer to a d768 language model?

For a frozen DOT LM checkpoint: on calibration rows (never scored), pick the initial-state scale alpha (s0 = alpha * e,
evaluation only; alpha = 1 is the ordinary model) whose ONE-pass next-token distribution is closest to the model's own
ordinary TWO-pass distribution (mean KL(two || one) over every scored position). Then, on disjoint measurement rows,
report the NLL at 1 / 2 / 4 passes with alpha = 1 and with the selected alpha (later passes continue from the same
initial state). No answer labels are used for the selection; the measurement uses the ordinary next-token targets.

  python -I scripts/dot_lm_onepass_calib.py --rows <rows> --run <base> <seed> <arm> [--run ...] --out <jsonl>
         [--calib 16 --measure 64 --batch 4 --device cuda|cpu]
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ALPHAS = (0., .1, .2, .3, .5, .75, 1., 1.25)


def logits(m, x, path, steps, alpha):
    m.eval_mode = dict(steps=int(steps), s0_scale=float(alpha))
    try:
        h = m.readout_hidden(m.hidden(x, path))[:, m.c.prefix - 1:-1]
        return F.linear(h.float(), m.embed.weight.float())
    finally:
        m.eval_mode = {}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rows', type=Path, required=True)
    p.add_argument('--run', nargs=3, action='append', required=True, metavar=('BASE', 'SEED', 'ARM'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--calib', type=int, default=16)
    p.add_argument('--measure', type=int, default=64)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
    p.add_argument('--sweep_r1', action='store_true', help='also report the one-pass NLL at every alpha of the grid')
    a = p.parse_args()
    from scripts.local_screen import load as load_rows
    from efficient_llm.warm_order.loop_screen import config_for, make_model, native_path
    rows, ids, _ = load_rows(a.rows)
    cal, mea = ids['calibration'][:a.calib], ids['measurement'][:a.measure]
    amp = torch.autocast('cuda', dtype=torch.bfloat16) if a.device == 'cuda' else torch.autocast('cpu', enabled=False)
    for base, seed, arm in a.run:
        torch.manual_seed(int(seed))
        m = make_model(config_for(arm), arm)
        st = torch.load(Path(base) / f's{seed}' / arm / 'terminal.pt', map_location='cpu', weights_only=False)
        if st['arm'] != arm:
            raise ValueError('checkpoint identity mismatch')
        m.load_state_dict(st['model'])
        m = m.to(a.device).eval()
        path = native_path(arm)
        kl = {al: 0. for al in ALPHAS}
        npos = 0
        with amp:
            for i in range(0, len(cal), a.batch):
                x = rows.batch(cal[i:i + a.batch], a.device)
                teacher = logits(m, x, path, 2, 1.).log_softmax(-1)
                for al in ALPHAS:
                    student = logits(m, x, path, 1, al).log_softmax(-1)
                    kl[al] += float(F.kl_div(student, teacher, log_target=True, reduction='sum'))
                npos += teacher.shape[0] * teacher.shape[1]
            kl = {al: v / npos for al, v in kl.items()}
            best = min(kl, key=kl.get)
            nll = {}
            for al in (ALPHAS if a.sweep_r1 else sorted({1., best})):
                for r in ((1, 2, 4) if al in (1., best) else (1,)):
                    tot, cnt = 0., 0
                    for i in range(0, len(mea), a.batch):
                        x = rows.batch(mea[i:i + a.batch], a.device)
                        lg = logits(m, x, path, r, al)
                        y = x[:, m.c.prefix:]
                        tot += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), reduction='sum'))
                        cnt += y.numel()
                    nll[f'alpha{al:g}_r{r}'] = round(tot / cnt, 5)
        res = dict(arm=arm, seed=int(seed), calib_rows=len(cal), measure_rows=len(mea), selected_alpha=best,
                   kl={f'{k:g}': round(v, 6) for k, v in kl.items()}, nll=nll)
        with a.out.open('a') as f:
            print(json.dumps(res), file=f, flush=True)
        print(json.dumps(res), flush=True)
        del m


if __name__ == '__main__':
    main()
