"""R45 links (scripts/r45_links.py): identity at init, R = 1 unchanged, the PDV algebra, gradients, test-time modes.
Runs on CUDA when available (fp32 eval, bf16-autocast train step), else CPU."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_tr_m2b2_sph1_'
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


def _models(kind):
    from efficient_llm.warm_order.loop_screen import config_for, make_model
    torch.manual_seed(0)
    base = make_model(config_for(P + 'cmpre_1x'), P + 'cmpre_1x').to(DEV).eval()
    torch.manual_seed(0)
    arm = make_model(config_for(P + f'{kind}_cmpre_1x'), P + f'{kind}_cmpre_1x').to(DEV).eval()
    missing, unexpected = arm.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith('r45.') for k in missing), (missing, unexpected)
    return base, arm


def _logits(model, x, R, path):
    model.eval_mode = dict(steps=R)
    try:
        return model.readout_hidden(model.hidden(x, path)).float()
    finally:
        model.eval_mode = {}


def _x(n=2, t=96):
    return torch.randint(0, 50000, (n, t), generator=torch.Generator().manual_seed(3)).to(DEV)


def test_identity_and_r1():
    from efficient_llm.warm_order.adaptation_runtime import measurement_runtime
    from efficient_llm.warm_order.loop_screen import native_path
    for kind in ('mvr', 'pdv'):
        base, arm = _models(kind)
        path, x = native_path(P + 'cmpre_1x'), _x()
        with torch.no_grad(), measurement_runtime(DEV):
            for R in (1, 2, 3, 4):  # zero init: the same function at every depth
                assert torch.equal(_logits(base, x, R, path), _logits(arm, x, R, path)), (kind, R)
            with torch.no_grad():  # switch the link on
                if kind == 'mvr':
                    arm.r45.alpha.normal_(0, .5)
                else:
                    arm.r45.w.weight.normal_(0, .05)
            assert torch.equal(_logits(base, x, 1, path), _logits(arm, x, 1, path)), kind  # R = 1 never relays
            d2 = (_logits(base, x, 2, path) - _logits(arm, x, 2, path)).abs().max()
            assert d2 > 1e-4, (kind, float(d2))
            arm._r45_mode = 'off'
            for R in (2, 4):
                assert torch.equal(_logits(base, x, R, path), _logits(arm, x, R, path)), (kind, 'off', R)
            for m in (('self', 'frz1', 'frz3') if kind == 'mvr' else ('freeze', 'source', 'dest')):
                arm._r45_mode = m
                y = _logits(arm, x, 5, path)
                assert torch.isfinite(y).all(), (kind, m)
            arm._r45_mode = None


def test_pdv_constant_b_is_base():
    """With b identical at every token the extra term sum_j A_ij (b_j - b_i) u_j vanishes: the output equals the base."""
    from efficient_llm.warm_order.adaptation_runtime import measurement_runtime
    from efficient_llm.warm_order.loop_screen import native_path
    base, arm = _models('pdv')
    with torch.no_grad():
        arm.r45.w.weight.normal_(0, .3)
    last = arm.core_extra[-1].post_attention_layernorm
    orig = last.forward
    const = torch.randn(768, device=DEV)

    def fake(x):  # replaces z (the last core FFN input) by one vector for every token, keeping the base computation
        o = orig(x)
        st = arm._link_state
        if st.get('cur_c') is not None:
            st['cur_z'] = const.expand_as(o).to(o.dtype)
        return o
    last.forward = fake  # the norm output is unchanged; only the recorded z is replaced
    path, x = native_path(P + 'cmpre_1x'), _x()
    with torch.no_grad(), measurement_runtime(DEV):
        for R in (2, 3):
            d = (_logits(base, x, R, path) - _logits(arm, x, R, path)).abs().max()
            assert d < 1e-3, float(d)
        arm._r45_mode = 'source'  # only + b_j u_j: no longer cancels
        d = (_logits(base, x, 3, path) - _logits(arm, x, 3, path)).abs().max()
        assert d > 1e-3, float(d)


def test_gradients():
    import scripts.loop_screen_study as study
    from efficient_llm.warm_order.adaptation_runtime import training_runtime
    from efficient_llm.warm_order.loop_screen import native_path
    for kind in ('mvr', 'pdv'):
        _, arm = _models(kind)
        arm.train()
        p = arm.r45.alpha if kind == 'mvr' else arm.r45.w.weight
        path, x = native_path(P + 'cmpre_1x'), _x()
        with training_runtime(DEV, fast_attention=False):
            for (n, k), want in (((0, 1), False), ((0, 2), True), ((2, 2), True)):
                arm.zero_grad(set_to_none=True)
                arm.train_steps = (n, k)
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == 'cuda'):
                    loss = arm.token_losses(x, path).mean()
                loss.backward()
                arm.train_steps = None
                g = p.grad
                has = g is not None and float(g.abs().sum()) > 0
                assert has == want, (kind, n, k, None if g is None else float(g.abs().sum()))


if __name__ == '__main__':
    test_identity_and_r1()
    print('identity / R1 / modes ok')
    test_pdv_constant_b_is_base()
    print('pdv constant-b ok')
    test_gradients()
    print('gradients ok')
