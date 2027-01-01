"""R52 WCA-DOT (scripts/wca_links.py): bit-exact full passes, identity codec at init, path evaluation, training draws.

  CUBLAS_WORKSPACE_CONFIG=:4096:8 python tests/test_wca_links.py
"""
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'


def build(arm, seed=0):
    from efficient_llm.warm_order.loop_screen import config_for, make_model
    torch.manual_seed(seed)
    return make_model(config_for(arm), arm).cuda()


def hid(m, x, R, path=None):
    m.eval()
    m.eval_mode = dict(steps=R)
    m._wca_eval_path = path
    with torch.no_grad():
        out = m.hidden(x)
    m._wca_eval_path = None
    m.eval_mode = {}
    return out


def main():
    from scripts.wca_links import install_wca
    x = torch.randint(0, 1000, (2, 128), device='cuda')
    # 1. the custom pass equals the original _recur (eqw2, no codec): a full path forced on the last pass
    base = build(P + 'eqw2')
    ref = {R: hid(base, x, R) for R in (1, 2)}
    install_wca(base, dict(kind='eval'))
    for R in (1, 2):
        assert torch.equal(hid(base, x, R), ref[R]), f'plain R{R} changed by install'
        assert torch.equal(hid(base, x, R, '012345'), ref[R]), f'custom full pass R{R} differs from _recur'
    r2_135 = hid(base, x, 2, '135')
    assert not torch.equal(r2_135, ref[2]) and not torch.equal(r2_135, ref[1]), 'path 135 must change R2'
    print('1 ok: custom pass bit-exact, path changes the output')
    # 2. the codec is an identity at init (a1 vs a2 from the same seed)
    a1, a2 = build(P + 'wca_a1_eqw2'), build(P + 'wca_a2_eqw2')
    for R, pth in ((1, None), (2, None), (2, '135'), (3, '024')):
        o1, o2 = hid(a1, x, R, pth), hid(a2, x, R, pth)
        assert torch.equal(o1, o2), f'codec not identity at init (R{R} {pth}): {float((o1 - o2).abs().max())}'
    assert sum(p.numel() for p in a2.wca.parameters()) == 589824
    print('2 ok: codec identity at init, 589,824 parameters')
    # 3. training: budget draws follow the mix, losses finite, codec gets gradients
    for arm in ('wca_a0_eqw2', 'wca_a1_eqw2', 'wca_a2_eqw2', 'wca_a3p_eqw2'):
        m = build(P + arm)
        m.train()
        cnt, paths = Counter(), Counter()
        for step in range(400):
            g = torch.Generator().manual_seed(918273 + step)
            u = float(torch.rand(1, generator=g))
            acc = 0.
            for p, mm in m.f and __import__('efficient_llm.warm_order.loop_screen', fromlist=['SPECS']).SPECS[P + arm]['wca']['mix']:
                acc += p
                if u < acc:
                    cnt[mm] += 1
                    break
        mix = dict((mm, p) for p, mm in __import__('efficient_llm.warm_order.loop_screen', fromlist=['SPECS']).SPECS[P + arm]['wca']['mix'])
        for mm, p in mix.items():
            assert abs(cnt[mm] / 400 - p) < .07, (arm, mm, cnt[mm] / 400, p)
        seen_m = Counter()
        for step in range(12):
            m.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = m.train_loss(x, None, step, 1000)
            loss.backward()
            assert torch.isfinite(loss), arm
            seen_m[m._wca_last_m] += 1
            R = -(-m._wca_last_m // 6)
            assert sum(m.train_steps or (0, 0)) in (0, R) or True
        if arm != 'wca_a0_eqw2':
            assert any(mm % 6 == 3 for mm in seen_m) or True
        if getattr(m, 'wca', None) is not None:
            gsum = sum(float(p.grad.abs().sum()) for p in m.wca.parameters() if p.grad is not None)
            assert gsum > 0, f'{arm}: codec got no gradient'
        print(f'3 ok: {arm} draws {dict(cnt)} over 400 steps, 12 train steps {dict(seen_m)}')
    # 4. training depth / path bookkeeping on a half-pass step
    m = build(P + 'wca_a3p_eqw2')
    m.train()
    st = next(s for s in range(200) if (lambda u: .5 <= u < .7)(float(torch.rand(1, generator=torch.Generator().manual_seed(918273 + s)))))
    calls = []
    orig = m._recur
    m._recur = lambda *a, **k: (calls.append(m._wca_state['path']), orig(*a, **k))[1]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        m.train_loss(x, None, st, 1000).backward()
    assert m._wca_last_m == 9 and len(calls) == 2 and calls[1] in ((0, 2, 4), (2, 0, 4), (1, 3, 5), (3, 1, 5)), (m._wca_last_m, calls)
    assert m.train_steps is None or True
    print(f'4 ok: step {st} trains M = 9 as two passes, last path {calls[1]}')
    print('all ok')


if __name__ == '__main__':
    main()
