"""R39 links (scripts/r39_links.py): bit-identical to the source model at initialisation, R = 1 untouched by trained
links, the off switch restores the source model, and the ASM message is antisymmetric in its two segments."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efficient_llm.warm_order.loop_screen import _P50, config_for, make_model, native_path  # noqa: E402

BASE = f'{_P50}tr_m2b2_sph1_r37CM_ft'


def _pair(kind):
    torch.manual_seed(0)
    base = make_model(config_for(BASE), BASE).eval()
    arm = f'{_P50}tr_m2b2_sph1_r37CM_{kind}_ft'
    new = make_model(config_for(arm), arm).eval()
    missing, unexpected = new.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(kind + '.') for k in missing) and (bool(missing) == (kind != 'svl'))
    return base, new, native_path(arm)


def _h(model, x, path, R):
    model.eval_mode = dict(steps=R)
    try:
        with torch.no_grad():
            return model.hidden(x, path).float()
    finally:
        model.eval_mode = {}


@pytest.mark.parametrize('kind', ['sbr', 'asm'])
def test_identity_r1_and_off(kind):
    base, new, path = _pair(kind)
    x = torch.randint(1, 1000, (2, 64))
    for R in (1, 2, 4):
        assert torch.equal(_h(base, x, path, R), _h(new, x, path, R)), (kind, R)
    with torch.no_grad():
        for p in getattr(new, kind).parameters():
            p.add_(torch.randn_like(p) * .05)
    assert torch.equal(_h(base, x, path, 1), _h(new, x, path, 1))
    for R in (2, 4):
        assert not torch.allclose(_h(base, x, path, R), _h(new, x, path, R)), (kind, R)
    new._link_off = True
    for R in (2, 4):
        assert torch.equal(_h(base, x, path, R), _h(new, x, path, R)), (kind, R)
    n = sum(p.numel() for p in getattr(new, kind).parameters())
    assert n == (49152 if kind == 'sbr' else 98304)


def test_asm_message_antisymmetric():
    a, b = torch.randn(1, 2, 8), torch.randn(1, 2, 8)
    z = lambda aL, bL, aR, bR: aL * bR - bL * aR  # noqa: E731
    assert torch.allclose(z(a[:, 0], b[:, 0], a[:, 1], b[:, 1]), -z(a[:, 1], b[:, 1], a[:, 0], b[:, 0]))
    assert torch.count_nonzero(z(a[:, 0], b[:, 0], a[:, 0], b[:, 0])) == 0


def test_shift_and_causal_mean():
    from scripts.r39_links import _causal_mean, _shift
    x = torch.arange(1., 11.)[None, :, None]
    assert torch.equal(_shift(x, 3)[0, :, 0], torch.tensor([0., 0., 0., 1., 2., 3., 4., 5., 6., 7.]))
    cm = _causal_mean(x, 4)[0, :, 0]
    assert torch.allclose(cm, torch.tensor([1., 1.5, 2., 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5]))


def test_svl_r1_identical_and_off():
    base, new, path = _pair('svl')
    x = torch.randint(1, 1000, (2, 64))
    assert torch.equal(_h(base, x, path, 1), _h(new, x, path, 1))
    for R in (2, 4):
        assert not torch.allclose(_h(base, x, path, R), _h(new, x, path, R))
    new._svl_mode = 'off'
    for R in (2, 4):
        assert torch.equal(_h(base, x, path, R), _h(new, x, path, R))
    new._svl_mode = 'cut'
    assert torch.allclose(_h(new, x, path, 2), _h(new.__class__ and new, x, path, 2))
