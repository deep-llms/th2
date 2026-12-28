"""R34 PTA-DOT (efficient_llm.warm_order.dot_recurrent.PTAMLP) on the LM DOT (1, 6, 1) d768 arm M3 + sph1. CPU only.
Bit parity with the base at theta = 0 and at R = 1 for any theta; 'off' equals the base at any depth; no state carried
between forwards; the trace recursion against a hand computation; theta gets no gradient at R = 1 and a gradient at
R >= 2; AdamW routing; a state_dict round trip through make_model."""
import torch
import torch.nn.functional as F

from efficient_llm.warm_order.dot_recurrent import PTAMLP
from efficient_llm.warm_order.loop_screen import STEPS, config_for, make_model, native_path

P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
BASE, PTA = P + 'tr_m2b2_sph1_eqt_2x', P + 'tr_m2b2_sph1_pta_eqt_2x'


def _losses(m, x, R, path):
    m.eval_mode = dict(steps=R)
    try:
        return m.token_losses(x, path)
    finally:
        m.eval_mode = {}


def test_pta_module_recursion():
    torch.manual_seed(0)
    base = torch.nn.Module()
    d, ff = 8, 6
    base.gate_proj, base.up_proj, base.down_proj = (torch.nn.Linear(d, ff, bias=False), torch.nn.Linear(d, ff, bias=False),
                                                   torch.nn.Linear(ff, d, bias=False))
    mod = PTAMLP(base, ff)
    with torch.no_grad():
        mod.pta_theta.copy_(torch.randn(ff))
    xs = [torch.randn(2, 3, d) for _ in range(4)]
    mod.reset(4)
    kappa, eta = 1.5 * torch.tanh(mod.pta_theta), mod.pta_eta
    m = None
    for t, x in enumerate(xs, 1):
        mod.loop = t
        got = mod(x)
        g, u = base.gate_proj(x), base.up_proj(x)
        if m is not None:
            g = g - kappa * m
        ref = base.down_proj(F.silu(g) * u)
        assert torch.allclose(got, ref, atol=1e-6)
        m = eta * torch.sigmoid(g) if m is None else (1 - eta) * m + eta * torch.sigmoid(g)
    assert mod._m is None  # the last pass writes no trace
    assert abs(float(eta[0]) - .65) < 1e-6 and abs(float(eta[-1]) - .18) < 1e-6


def test_lm_pta_parity_state_grad_and_reload():
    assert STEPS[BASE] == STEPS[PTA]
    torch.manual_seed(4)
    mb = make_model(config_for(BASE), BASE)
    torch.manual_seed(4)
    mp = make_model(config_for(PTA), PTA)
    assert len(mp._pta) == 6 and all(isinstance(b, PTAMLP) for b in mp._pta)
    extra = sum(p.numel() for n, p in mp.named_parameters() if n.endswith('pta_theta'))
    assert extra == 6 * 2048
    sb, sp = mb.state_dict(), mp.state_dict()
    ren = {k.replace('.mlp.base.', '.mlp.'): v for k, v in sp.items() if not k.endswith('pta_theta')}
    assert set(ren) == set(sb) and all(torch.equal(sb[k], v) for k, v in ren.items())
    x = torch.randint(0, 5000, (2, mb.c.prefix + 24))
    path = native_path(BASE)
    mb.eval(), mp.eval()
    with torch.no_grad():
        refs = {R: _losses(mb, x, R, path) for R in (1, 2, 4)}
        for R in (1, 2, 4):  # theta = 0: identical at every depth
            assert torch.equal(_losses(mp, x, R, path), refs[R])
        for b in mp._pta:
            b.pta_theta.copy_(torch.randn(2048))
        assert torch.equal(_losses(mp, x, 1, path), refs[1])  # R = 1 never reads theta
        a4 = _losses(mp, x, 4, path)
        assert not torch.equal(a4, refs[4])
        _losses(mp, x, 2, path)
        assert torch.equal(_losses(mp, x, 4, path), a4)  # nothing carried between forwards
        for b in mp._pta:
            b.ev = {'off': True}
        assert torch.equal(_losses(mp, x, 4, path), refs[4])
        for b in mp._pta:
            b.ev = {'freeze': 2}
        f2 = _losses(mp, x, 4, path)
        for b in mp._pta:
            b.ev = {'mean': {t: torch.full((2048,), .3) for t in (2, 3)}}
        mn = _losses(mp, x, 4, path)
        for b in mp._pta:
            b.ev = {}
        assert torch.isfinite(f2).all() and torch.isfinite(mn).all() and not torch.equal(f2, a4)
    mp.train()
    seen = {}
    for step in range(16):
        mp.zero_grad(set_to_none=True)
        mp.train_steps = None
        mp.train_loss(x, path, step, 1000).backward()
        r = int(mp._last_r)
        seen.setdefault(r == 1, all(b.pta_theta.grad is not None and bool(b.pta_theta.grad.abs().sum()) for b in mp._pta)
                        if r > 1 else all(b.pta_theta.grad is None for b in mp._pta))
    assert seen.get(True) is True and seen.get(False) is True
    opt = mp.optimizer(1e-3) if hasattr(mp, 'optimizer') else None
    if opt is not None:
        names = {id(p): n for n, p in mp.named_parameters()}
        kinds = {names[id(p)]: g.get('kind') for g in opt.param_groups for p in g['params']}
        assert all(v == 'adamw' for k, v in kinds.items() if k.endswith('pta_theta'))
    m2 = make_model(config_for(PTA), PTA)
    m2.load_state_dict(mp.state_dict())
    assert all(torch.equal(a, b) for a, b in zip(m2._pta[0].parameters(), mp._pta[0].parameters()))
