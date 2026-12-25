"""Variable-binding probe for the LM checkpoints (council R09: Codex 02 section 4, evaluation half; Gemini 05 agreed with the
k = 1 gate). Evaluation only.

A prompt is a Python REPL transcript: four chains, each an initial `>>> v = <digit>` and k copy lines `>>> w = v`, the
lines of the four chains interleaved at random (dependencies kept), then `>>> print(<end of one chain>)` and a newline;
the answer is that chain's digit (one token). The four chains always have the same length k, so the position of the
queried chain's last line carries no information. Scores: the answer's rank among the four chain digits (acc4, chance
25%), full-vocabulary top-1 and the answer log-probability, per k and per loop count R.

  build (local, tokenizer):  python scripts/varbind_probe.py build --tokenizer DIR --out resources/varbind_20261226.json
  score (node):              python scripts/varbind_probe.py score --prompts FILE --run RUN --arm ARM --seed 4
                                    --steps 1 2 4 8 16 32 --device cuda --output DIR
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NAMES = 'abcdefghijkmnpqrstuvwyz'  # single letters (x reserved for nothing; l, o dropped as look-alikes)


def make_prompt(rng, k):
    import numpy as np
    names = list(rng.permutation(list(NAMES))[:4 * (k + 1)])
    digits = [int(d) for d in rng.permutation(np.arange(1, 10))[:4]]
    chains = [names[c * (k + 1):(c + 1) * (k + 1)] for c in range(4)]
    nxt = [0] * 4
    lines = []
    while any(n <= k for n in nxt):
        c = int(rng.choice([i for i in range(4) if nxt[i] <= k]))
        j = nxt[c]
        lines.append(f'>>> {chains[c][0]} = {digits[c]}' if j == 0 else f'>>> {chains[c][j]} = {chains[c][j - 1]}')
        nxt[c] += 1
    q = int(rng.integers(4))
    text = '\n'.join(lines) + f'\n>>> print({chains[q][-1]})\n'
    return text, digits, q


def build(a):
    import numpy as np
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(a.tokenizer) / 'tokenizer.json'))
    digit_id = {d: tok.encode(str(d)).ids for d in range(1, 10)}
    if any(len(v) != 1 for v in digit_id.values()):
        raise SystemExit('a digit is not one token')
    digit_id = {d: v[0] for d, v in digit_id.items()}
    out = dict(tokenizer_sha=None, sets={})
    rng = np.random.default_rng(a.seed)
    for k in a.k:
        items = []
        for _ in range(a.n):
            text, digits, q = make_prompt(rng, k)
            ids = tok.encode(text).ids
            # the answer follows the final newline as a bare digit: check it tokenizes the same inside the transcript
            full = tok.encode(text + str(digits[q])).ids
            if full[:-1] != ids or full[-1] != digit_id[digits[q]]:
                raise SystemExit(f'tokenization of the answer differs: {text!r}')
            items.append(dict(ids=ids, answer=digit_id[digits[q]], cands=[digit_id[d] for d in digits]))
        out['sets'][str(k)] = items
        print('k', k, 'prompts', len(items), 'tokens', min(len(i['ids']) for i in items), max(len(i['ids']) for i in items))
    Path(a.out).write_text(json.dumps(out) + '\n')


def score(a):
    import numpy as np
    import torch
    from torch.nn import functional as F
    import scripts.loop_screen_study as loop
    from efficient_llm.warm_order.loop_screen import config_for, native_path
    from scripts.anchor_long_study import anchor_runtime, measurement_runtime
    prompts = json.loads(Path(a.prompts).read_text())['sets']
    model = loop.build(config_for(a.arm), a.arm, a.device, a.seed)
    state = torch.load(Path(a.run) / 'terminal.pt', map_location=a.device, weights_only=False)
    if state.get('arm') not in (None, a.arm) or state.get('seed') not in (None, a.seed):
        raise SystemExit(f"checkpoint is {state.get('arm')} seed {state.get('seed')}")
    model.load_state_dict(state['model'])
    del state
    model.eval()
    path = native_path(a.arm)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    res = dict(arm=a.arm, seed=a.seed, results={})
    for R in a.steps:
        t0 = time.time()
        model.eval_mode = dict(steps=int(R))
        res['results'][str(R)] = {}
        for k, items in prompts.items():
            acc4, top1, lp = [], [], []
            with torch.inference_mode(), measurement_runtime(a.device), anchor_runtime(a.device):
                for i in range(0, len(items), a.batch):
                    chunk = items[i:i + a.batch]
                    L = max(len(it['ids']) for it in chunk)
                    x = torch.zeros(len(chunk), L, dtype=torch.long, device=a.device)
                    last = torch.tensor([len(it['ids']) - 1 for it in chunk], device=a.device)
                    for b, it in enumerate(chunk):  # right padding: a causal model's earlier positions are unaffected
                        x[b, :len(it['ids'])] = torch.tensor(it['ids'], device=a.device)
                    h = model.readout_hidden(model.hidden(x, path))
                    h = h[torch.arange(len(chunk), device=a.device), last]
                    logits = F.linear(h, model.embed.weight).float()
                    logp = logits.log_softmax(-1)
                    ans = torch.tensor([it['answer'] for it in chunk], device=a.device)
                    cands = torch.tensor([it['cands'] for it in chunk], device=a.device)
                    pick = cands.gather(1, logits.gather(1, cands).argmax(1, keepdim=True)).squeeze(1)
                    acc4.append((pick == ans).float().cpu())
                    top1.append((logits.argmax(-1) == ans).float().cpu())
                    lp.append(logp.gather(1, ans[:, None]).squeeze(1).cpu())
            res['results'][str(R)][k] = dict(acc4=float(torch.cat(acc4).mean()), top1=float(torch.cat(top1).mean()),
                                             answer_logp=float(torch.cat(lp).mean()), n=len(items))
        model.eval_mode = {}
        print('R%d' % R, ' '.join('k%s acc4 %.3f top1 %.3f' % (k, v['acc4'], v['top1'])
                                  for k, v in res['results'][str(R)].items()), '(%.0fs)' % (time.time() - t0), flush=True)
    (out / 'varbind.json').write_text(json.dumps(res, indent=1) + '\n')
    print('VARBIND_DONE', flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='mode', required=True)
    b = sub.add_parser('build')
    b.add_argument('--tokenizer', required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--k', type=int, nargs='+', default=[1, 2, 4])
    b.add_argument('--n', type=int, default=256)
    b.add_argument('--seed', type=int, default=20261226)
    s = sub.add_parser('score')
    s.add_argument('--prompts', required=True)
    s.add_argument('--run', required=True)
    s.add_argument('--arm', required=True)
    s.add_argument('--seed', type=int, required=True)
    s.add_argument('--steps', type=int, nargs='+', default=[1, 2, 4, 8, 16, 32])
    s.add_argument('--device', default='cuda')
    s.add_argument('--batch', type=int, default=32)
    s.add_argument('--output', required=True)
    a = p.parse_args()
    build(a) if a.mode == 'build' else score(a)


if __name__ == '__main__':
    main()
