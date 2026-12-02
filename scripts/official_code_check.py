"""Check one environment's official-code baseline on CPU (no GPU work): the vendored files are byte-identical to the
pinned revisions, and with copied weights the official-code model equals the verified port (same checks as
tests/test_dot_recurrent.py Huginn/Ouro/MoROfficialCodeTests; the runner's exec tree ships code only, not tests).

usage: python scripts/official_code_check.py huginn|ouro|mor|parcae  (huginn, parcae: a2_env; ouro: ouro_env; mor: mor_env)
Prints OFFICIAL_CODE_CHECK <kind> PASS / FAIL and exits non-zero on failure.
"""
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from efficient_llm.warm_order.full_methods import make_full_model  # noqa: E402
from efficient_llm.warm_order.model import Config  # noqa: E402

PINS = {
    'huginn': {'raven_modeling_minimal.py': 'a1d447da93c605a6dc11fbc17cbc7185663f4a41ae12335b34b5847edf0f84aa',
               'raven_config_minimal.py': '36a39939e76dc9e8f7563187c6498e012ca7f64a3d86b32ff1daa7f4c41a4278'},
    'ouro': {'modeling_ouro.py': 'c5c68fbb368ce2909c257ae2afc50719be8c91539333d3295e19312c4316f413',
             'configuration_ouro.py': '950443e32929047aa08d02abad2e1888bc1914b3db988d3d675f70787f65dafb'},
}


def close(a, b, what):
    torch.testing.assert_close(a, b, rtol=0, atol=1e-5, msg=what)


def tokens(c):
    return torch.randint(0, c.vocab, (2, c.length), generator=torch.Generator().manual_seed(1))


def files(kind):
    root = ROOT/'efficient_llm/baselines'/f'{kind}_official'
    if kind in ('mor', 'parcae'):
        pins = dict(line.split(maxsplit=1)[::-1] for line in (root/'SHA256SUMS').read_text().splitlines())
        assert len(pins) == {'mor': 22, 'parcae': 48}[kind], len(pins)
    else:
        pins = PINS[kind]
    for name, digest in pins.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest, name
    return len(pins)


def huginn():
    c = Config(d=32, heads=4, kv_heads=4, head_dim=8, ff=64, vocab=97, prefix=4, length=16)
    f = dict(prelude=2, core=4, coda=2, mean_recurrence=1, backprop=1)
    torch.manual_seed(0)
    off = make_full_model(c, 'huginn_off_check', dict(full=dict(f, kind='huginn_official')))
    port = make_full_model(c, 'huginn_port_check', dict(full=dict(f, kind='huginn')))
    sd = {k.replace('transformer.wte.', 'embed.').replace('transformer.core_block.', 'core.').replace('transformer.', ''): v
          for k, v in off.raven.state_dict().items() if k not in ('freqs_cis', 'lm_head.weight')}
    port.load_state_dict(sd, strict=True)
    x = tokens(c)
    for steps in (1, 3):
        for m in (off, port):
            m.eval().eval_mode = dict(steps=steps)
        with torch.no_grad():
            close(off.token_losses(x), port.token_losses(x), f'eval r={steps}')
    for m in (off, port):
        m.train()
        m.eval_mode = {}
        m.train_steps = (1, 1)
        m.generator = torch.Generator().manual_seed(7)
        m.zero_grad()
    lo, lp = off.token_losses(x).mean(), port.token_losses(x).mean()
    lo.backward()
    lp.backward()
    close(lo, lp, 'train loss')
    go = {k.replace('raven.transformer.wte.', 'embed.').replace('raven.transformer.core_block.', 'core.')
          .replace('raven.transformer.', ''): p.grad for k, p in off.named_parameters() if p.grad is not None}
    for k, p in port.named_parameters():
        close(go[k], p.grad, f'grad {k}')


def ouro():
    c = Config(d=32, heads=4, kv_heads=4, head_dim=8, ff=64, vocab=97, prefix=4, length=16)
    torch.manual_seed(0)
    off = make_full_model(c, 'ouro_off_check', dict(full=dict(kind='ouro_official', layers=2, steps=3)))
    port = make_full_model(c, 'ouro_port_check', dict(full=dict(kind='ouro', layers=2, steps=3)))
    for layer in port.layers:
        layer.self_attn.theta = 1000000.0  # the published rope_theta (the port's default is 1e4)
    port.load_state_dict({k.replace('ouro.model.embed_tokens.', 'embed.').replace('ouro.model.', '').replace('ouro.', ''): v
                          for k, v in off.state_dict().items()}, strict=True)
    x = tokens(c)
    for m in (off, port):
        m.eval()
    with torch.no_grad():
        hs_o, g_o = off.states(x, 3)
        hs_p, g_p = port.states(x, 3)
        for a, b in zip(hs_o + g_o, hs_p + g_p):
            close(a, b, 'states')
        for mode in ({}, dict(read=2), dict(q=.7), dict(mix=True), dict(steps=5)):
            off.eval_mode = port.eval_mode = mode
            close(off.token_losses(x), port.token_losses(x), f'eval {mode}')
    off.eval_mode = port.eval_mode = {}
    for m in (off, port):
        m.train()
        m.zero_grad()
    lo, lp = off.train_loss(x, None, 5, 100), port.train_loss(x, None, 5, 100)
    lo.backward()
    lp.backward()
    close(lo, lp, 'train loss')


def mor():
    c = Config(d=48, heads=6, kv_heads=2, head_dim=8, ff=64, vocab=97, prefix=4, length=16)  # GQA 3:1 as published
    f = dict(base_depth=2, recursions=3)
    torch.manual_seed(0)
    off = make_full_model(c, 'mor_off_check', dict(full=dict(f, kind='mor_official')))
    port = make_full_model(c, 'mor_port_check', dict(full=dict(f, kind='mor')))
    port.load_state_dict({k: v.detach() for k, v in off.port_state().items()}, strict=True)
    x = tokens(c)
    off.train()
    port.train()
    close(off.train_loss(x, None, 3, 100), port.train_loss(x, None, 3, 100), 'train loss (top-k + aux)')
    off.eval()
    port.eval()
    with torch.no_grad():
        off.eval_mode = port.eval_mode = dict(route='topk')
        close(off.token_losses(x), port.token_losses(x), 'eval top-k')
        off.eval_mode = port.eval_mode = {}
        close(off.token_losses(x), port.token_losses(x), 'eval causal rule')


def parcae():
    """Parcae and its GPT (no port: the wrapper calls the authors' modules): the wrapper's final hidden state equals the
    ln_f output of the authors' own forward, exactly, at r = 1 and 2 (Parcae) and for the 8-layer GPT. Their code imports
    triton at load, so a GPU must be visible (the check itself runs on CPU)."""
    c = Config(d=256, heads=2, kv_heads=2, head_dim=128, ff=1024, vocab=97, prefix=4, length=256)
    x = torch.randint(0, c.vocab, (2, c.length), generator=torch.Generator().manual_seed(1))
    for f, pairs in ((dict(kind='parcae_official', prelude=2, core=4, coda=2, mean_recurrence=2, backprop=1), (1, 2)),
                     (dict(kind='parcae_gpt_official', layers=8), (None,))):
        torch.manual_seed(0)
        m = make_full_model(c, 'parcae_check', dict(full=f)).eval()
        for r in pairs:
            got = {}
            hook = m.parcae.transformer.ln_f.register_forward_hook(lambda mod, i, o: got.__setitem__('h', o))
            with torch.no_grad():
                kw = {} if r is None else dict(num_steps_pair=torch.tensor([r, 0]))
                m.parcae(x, **kw)  # no labels: their plain logits path (the fused training head is triton-only)
                if r is not None:
                    m.eval_mode = dict(steps=r)
                ours = m.hidden(x)
            hook.remove()
            torch.testing.assert_close(ours, got['h'], rtol=0, atol=0, msg=f'{f["kind"]} r={r}')


def main():
    kind = sys.argv[1]
    import transformers
    out = dict(kind=kind, torch=torch.__version__, transformers=transformers.__version__)
    try:
        out['vendored_files'] = files(kind)
        {'huginn': huginn, 'ouro': ouro, 'mor': mor, 'parcae': parcae}[kind]()
        out['status'] = 'PASS'
    except Exception as e:  # report and fail
        out.update(status='FAIL', error=f'{type(e).__name__}: {e}'[:400])
    print('OFFICIAL_CODE_CHECK', json.dumps(out, sort_keys=True), flush=True)
    sys.exit(out['status'] != 'PASS')


if __name__ == '__main__':
    main()
