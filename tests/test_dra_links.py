"""DRA (scripts/dra_links.py): identity at init, R = 1 unchanged, gradients at R >= 2, test-time modes."""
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
    arm = make_model(config_for(P + f'dra{kind}_cmpre_1x'), P + f'dra{kind}_cmpre_1x').to(DEV).eval()
    missing, unexpected = arm.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith('dra.') for k in missing), (missing, unexpected)
    return base, arm


def _logits(model, x, R, path):
    model.eval_mode = dict(steps=R)
    try:
        return model.readout_hidden(model.hidden(x, path)).float()
    finally:
        model.eval_mode = {}


def _x(n=2, t=96):
    return torch.randint(0, 50000, (n, t), generator=torch.Generator().manual_seed(3)).to(DEV)


def test_all():
    import scripts.loop_screen_study as study  # noqa: F401
    from efficient_llm.warm_order.adaptation_runtime import measurement_runtime, training_runtime
    from efficient_llm.warm_order.loop_screen import native_path
    path, x = native_path(P + 'cmpre_1x'), _x()
    for kind in ('v0', 'v1', 'v2', 'v4'):
        base, arm = _models(kind)
        with torch.no_grad(), measurement_runtime(DEV):
            for R in (1, 2, 3, 4):
                assert torch.equal(_logits(base, x, R, path), _logits(arm, x, R, path)), (kind, 'init', R)
            for n, p_ in arm.dra.named_parameters():  # switch the gate on
                if n in ('beta', 'w', 'wc', 'Bg', 'bg') or n.startswith('h_b'):
                    p_.normal_(0, .05)
            assert torch.equal(_logits(base, x, 1, path), _logits(arm, x, 1, path)), (kind, 'R1')
            d2 = (_logits(base, x, 3, path) - _logits(arm, x, 3, path)).abs().max()
            assert d2 > 1e-4, (kind, float(d2))
            for m in ('off', 'mean', 'shuf'):
                arm._dra_mode = m
                y = _logits(arm, x, 4, path)
                assert torch.isfinite(y).all(), (kind, m)
                if m == 'off':
                    assert torch.equal(_logits(base, x, 4, path), y), (kind, 'off')
            arm._dra_mode = None
        arm.train()
        params = [p_ for n, p_ in arm.dra.named_parameters() if n != 'A' and not n.startswith('h_a')]
        with training_runtime(DEV, fast_attention=False):
            for (n, k), want in (((0, 1), False), ((0, 2), True), ((2, 2), True)):
                arm.zero_grad(set_to_none=True)
                arm.train_steps = (n, k)
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == 'cuda'):
                    loss = arm.token_losses(x, path).mean()
                loss.backward()
                arm.train_steps = None
                has = any(p_.grad is not None and float(p_.grad.abs().sum()) > 0 for p_ in params)
                assert has == want, (kind, n, k)
        print(kind, 'ok')


if __name__ == '__main__':
    test_all()
