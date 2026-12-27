"""R30: DC-DOT hooks on the LM DOT (1, 6, 1) d768 arm Cap2 + sph1 (efficient_llm.warm_order.loop_screen make_model).
CPU only. Parity with the base at initialisation, the draft tensors untouched by an R = 1 step, optimizer routing, and a
state_dict round trip through make_model (every evaluation stage builds the model this way)."""
import torch

from efficient_llm.warm_order.loop_screen import STEPS, config_for, make_model, native_path

P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
BASE, DC, SH = P + 'tr_cap2_sph1_eqtx_2x', P + 'tr_cap2_sph1_dc_eqtx_2x', P + 'tr_cap2_sph1_dcsh_eqtx_2x'


def _models():
    out = []
    for arm in (BASE, DC, SH):
        torch.manual_seed(4)
        out.append(make_model(config_for(arm), arm))
    return out


def test_lm_dc_parity_routing_and_reload():
    assert STEPS[BASE] == STEPS[DC] == STEPS[SH]
    mb, md, ms = _models()
    assert md.dc.n_core == 6 and ms.dc.n_core == 6  # blocks[1], blocks[2] and the four core_extra blocks
    sd = mb.state_dict()
    assert all(torch.equal(sd[k], v) for k, v in md.state_dict().items() if k in sd)
    x = torch.randint(0, 5000, (2, mb.c.prefix + 24))
    path = native_path(BASE)
    for m in (mb, md, ms):
        m.eval()
    with torch.no_grad():
        for R in (1, 2, 4):
            ref = None
            for m in (mb, md, ms):
                m.eval_mode = dict(steps=R)
                got = m.token_losses(x, path)
                m.eval_mode = {}
                ref = got if ref is None else ref
                assert torch.equal(got, ref)
    md.train()
    seen = {}
    for step in range(12):  # depth_mix (0.35, 1), (0.65, 2): both depths occur
        md.zero_grad(set_to_none=True)
        md.train_loss(x, path, step, 1000).backward()
        seen.setdefault(md._last_r, {n: p.grad is not None for n, p in md.dc.named_parameters()})
    assert set(seen) == {1, 2}
    assert not seen[1]['gain.0'] and not seen[1]['gate.0'] and seen[1]['gain.1'] and seen[1]['o_B.0.weight']
    assert seen[2]['gain.0'] and seen[2]['gain.1']
    opt = md.optimizer(1e-3)
    names = {id(p): n for n, p in md.named_parameters()}
    kinds = {names[id(p)]: g['kind'] for g in opt.param_groups for p in g['params'] if names[id(p)].startswith('dc.')}
    assert all(v == 'adamw' for k, v in kinds.items() if k.startswith(('dc.gain', 'dc.gate')))
    assert all(v == 'muon' for k, v in kinds.items() if k.endswith('.weight'))
    m2 = make_model(config_for(DC), DC)
    m2.load_state_dict(md.state_dict())


def test_m3_sph1_dc_arms_parity_and_counts():
    """R30 round 2: the M3 + sph1 base and DC full / shared / exit on it (same steps, parity at init, matched counts)."""
    arms = [P + f'tr_m2b2_sph1{t}_eqt_2x' for t in ('', '_dc', '_dcsh', '_dcex')]
    ms = []
    for a in arms:
        torch.manual_seed(4)
        ms.append(make_model(config_for(a), a))
    assert len({STEPS[a] for a in arms}) == 1
    nb = sum(p.numel() for p in ms[0].parameters())
    extra = [sum(p.numel() for p in m.parameters()) - nb for m in ms[1:]]
    assert extra[0] == 970752 and abs(extra[2] - extra[0]) / extra[0] < .01
    x = torch.randint(0, 5000, (2, ms[0].c.prefix + 24))
    path = native_path(arms[0])
    for m in ms:
        m.eval()
    with torch.no_grad():
        for R in (1, 3, 6):
            out = []
            for m in ms:
                m.eval_mode = dict(steps=R)
                out.append(m.token_losses(x, path))
                m.eval_mode = {}
            assert all(torch.equal(out[0], o) for o in out[1:])
