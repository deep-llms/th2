"""R38 answer-loss pilot (council R38, temp/council/R38/01_codex.md section 2; user 29 Dec: run it, judge depth inside
the trained range R1-R6). Continued training of a finished R37 CM checkpoint on 'code + one call -> return value'
examples (scripts/r38_prep.py), one example per row (right-padded, padding never scored):
  --mode answer   cross-entropy on the answer tokens only (' ' + RHS + '\\n', the newline is the end mark)
  --mode full     cross-entropy on every token after the first (prefix 1)
Per-example mean, then the batch mean. Everything else is shared by the two modes: the examples and their order (a
permutation of the train split seeded by (38, seed)), the depth sequence (the CM arm's depth_mix U{1..6} seeded by
the step, gradient through every pass), the LR recipe (the CM arm's ft spec: warm-up, plateau at 10% of the
pretraining plateau peak, linear decay over the last half), the CM source optimizer state, clipping at 1.

  python -u scripts/r38_sft.py --src CM_RUN_DIR --arm ARM --data R38_OUT --mode answer|full --seed 4 --out OUT
      [--steps 4096] [--batch 16]
"""
import argparse
import hashlib
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
PAD, BUCKET = 0, 64


class Examples:
    def __init__(self, path):
        z = np.load(path)
        self.ids, self.off, self.plen = z['ids'], z['off'], z['plen']

    def __len__(self):
        return len(self.plen)

    def batch(self, idx, mode, device):
        """Right-padded tokens (B, L) and target weights (B, L - 1): w[b, t] = 1 when x[b, t + 1] is scored."""
        seqs = [self.ids[self.off[i]:self.off[i + 1]].astype(np.int64) for i in idx]
        L = max(len(s) for s in seqs)
        L = min(512, -(-L // BUCKET) * BUCKET)
        x = np.full((len(idx), L), PAD, dtype=np.int64)
        w = np.zeros((len(idx), L - 1), dtype=np.float32)
        for b, (i, s) in enumerate(zip(idx, seqs)):
            x[b, :len(s)] = s
            lo = int(self.plen[i]) - 1 if mode == 'answer' else 0  # target t + 1 >= plen (answer) or >= 1 (full)
            w[b, lo:len(s) - 1] = 1.
        return torch.as_tensor(x, device=device), torch.as_tensor(w, device=device)


def masked_token_losses(self, x, path, **kwargs):
    """Replaces EmbeddingAnchor.token_losses for this pilot: (B, 1) per-example mean CE over the weighted targets, so
    the arm's own train_loss (depth sampling, auxiliary terms) returns their batch mean."""
    w = self._r38_w
    h = self.readout_hidden(self.hidden(x, path, **kwargs))[:, :-1]
    sel = w > 0
    rows = torch.arange(x.shape[0], device=x.device)[:, None].expand_as(w)[sel]
    ce = F.cross_entropy(F.linear(h[sel], self.embed.weight).float(), x[:, 1:][sel], reduction='none')
    tot = torch.zeros(x.shape[0], device=x.device, dtype=ce.dtype).index_add_(0, rows, ce)
    return (tot / sel.sum(1).clamp_min(1))[:, None]


def main():
    a = argparse.ArgumentParser()
    for k in ('--src', '--data', '--out'):
        a.add_argument(k, type=Path, required=True)
    a.add_argument('--arm', required=True)
    a.add_argument('--src-arm', default=None, help='R39: the source checkpoint arm when ARM adds new modules')
    a.add_argument('--mode', choices=('answer', 'full'), required=True)
    a.add_argument('--seed', type=int, required=True)
    a.add_argument('--steps', type=int, default=4096)
    a.add_argument('--batch', type=int, default=16)
    a.add_argument('--device', default='cuda')
    a = a.parse_args()
    import scripts.loop_screen_study as L
    from efficient_llm.warm_order.adaptation_runtime import training_runtime
    from efficient_llm.warm_order.embedding_anchor_runtime import anchor_runtime
    from efficient_llm.warm_order.loop_screen import SPECS, STEPS, config_for, native_path, train_passes
    L.DEVICE = a.device
    spec = SPECS[a.arm]
    if not (spec.get('ft') and (spec.get('dotrec') or {}).get('depth_mix')):
        raise ValueError(f'{a.arm} is not a depth-mixture fine-tune arm')
    src = a.src/'terminal.pt'
    src_arm = a.src_arm or a.arm
    state = torch.load(src, map_location='cpu', weights_only=False)
    if state.get('arm') != src_arm or state.get('seed') not in (None, a.seed):
        raise ValueError(f"source is {state.get('arm')} seed {state.get('seed')}")
    a.out.mkdir(parents=True, exist_ok=False)
    model = L.build(config_for(a.arm), a.arm, a.device, a.seed)
    opt = L.make_optimizer(model, a.arm)
    if src_arm == a.arm:
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
    else:  # R39: the new modules start from their own initialisation; every source tensor and its optimizer moments by name
        new_prefix = tuple(k + '.' for k in ('sbr', 'asm'))
        missing, unexpected = model.load_state_dict(state['model'], strict=False)
        if unexpected or any(not k.startswith(new_prefix) for k in missing):
            raise ValueError(f'R39 load: missing {missing} unexpected {unexpected}')
    if src_arm != a.arm and not missing:  # R40 SVL: the same parameters, only the loop update differs
        opt.load_state_dict(state['optimizer'])
        print('R39 load: no new tensors, optimizer state loaded as is', flush=True)
    elif src_arm != a.arm:
        ref = L.build(config_for(src_arm), src_arm, a.device, a.seed)
        ref.load_state_dict(state['model'])
        ref_opt = L.make_optimizer(ref, src_arm)
        ref_opt.load_state_dict(state['optimizer'])
        mine = dict(model.named_parameters())
        copied = 0
        for n, p in ref.named_parameters():
            if p in ref_opt.state:
                opt.state[mine[n]] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in ref_opt.state[p].items()}
                copied += 1
        print(f'R39 load: {len(missing)} new tensors, optimizer state copied for {copied} source tensors', flush=True)
        del ref, ref_opt
    if hasattr(opt, 't'):
        opt.t = max(int(STEPS[a.arm]), 300)  # as loop_screen_study.fit for a fine-tune (Muon decay 0, momentum final)
    src_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    del state
    model.token_losses = types.MethodType(masked_token_losses, model)
    data = Examples(a.data/'train.npz')
    need = a.steps * a.batch
    if len(data) < need:
        raise ValueError(f'{len(data)} train examples < {need}')
    order = np.random.default_rng((38, a.seed)).permutation(len(data))[:need]
    path = native_path(a.arm)
    binding = dict(r38=dict(mode=a.mode, steps=a.steps, batch=a.batch, src=str(src), src_sha256=src_sha, src_arm=src_arm,
                            data=str(a.data), train_sha256=hashlib.sha256((a.data/'train.npz').read_bytes()).hexdigest()))
    log, started = [], time.time()
    scored = 0
    with training_runtime(a.device, fast_attention=bool(spec.get('fast_attn'))), anchor_runtime(a.device):
        for step in range(a.steps):
            for g in opt.param_groups:
                g['lr'] = L.step_lr(model, a.arm, step, a.steps)
            model.passes = train_passes(a.arm, step) or spec.get('passes', 3)
            model.train_progress = step / a.steps
            model.train()
            x, w = data.batch(order[step * a.batch:(step + 1) * a.batch], a.mode, a.device)
            model._r38_w = w
            scored += int((w > 0).sum())
            opt.zero_grad(set_to_none=True)
            with torch.autocast(a.device, dtype=torch.bfloat16):
                loss = L.train_objective(model, x, path, step, a.steps)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            model._r38_w = None
            if (step + 1) % 128 == 0 or step == 0:
                rec = dict(step=step + 1, loss=float(loss.detach()), r=int(getattr(model, '_last_r', 0)),
                           lr=opt.param_groups[0]['lr'], elapsed=time.time() - started, scored_tokens=scored)
                log.append(rec)
                print(json.dumps(rec), flush=True)
                (a.out/'progress.json').write_text(json.dumps(rec) + '\n')
    del model.token_losses  # back to the class method before saving / evaluating
    secs = time.time() - started
    binding['r38'].update(train_seconds=secs, scored_tokens=scored)
    L.save_state(a.out/'terminal.pt', model, opt, a.seed, a.arm, a.steps, binding)
    (a.out/'train_log.json').write_text(json.dumps(dict(binding=binding, log=log), indent=1) + '\n')
    print('DONE', json.dumps(binding), flush=True)


if __name__ == '__main__':
    main()
