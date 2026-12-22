"""L262: at the Huginn-depth recipe - shortcuts with the backprop window kept (tap gradient on / off), the final pass's
T_in output fed to the coda (zero-init gate), and DOT without T_out."""
import unittest

import torch

from efficient_llm.warm_order.loop_screen import SPECS, config_for, make_model, native_path

P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'


def build(t, seed=0, **dotrec):
    a = P + t
    torch.manual_seed(seed)
    m = make_model(config_for(a), a)
    if dotrec:
        m.f = dict(m.f, **dotrec)
    return m, native_path(a)


def core_calls(m, path, x, steps):
    core = [m.blocks[1], m.blocks[2], *m.core_extra]
    calls = []
    hooks = [b.register_full_backward_hook(lambda mod, gi, go, j=j: calls.append(j)) for j, b in enumerate(core)]
    m.train()
    m.train_steps = steps
    loss = m.token_losses(x, path).mean()
    m.zero_grad(set_to_none=True)
    loss.backward()
    m.train_steps = None
    for h in hooks:
        h.remove()
    return float(loss), sorted(calls), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}


class TestL262(unittest.TestCase):
    x = torch.randint(0, 1000, (2, 64))

    def test_specs_differ_from_s1x_r32_only_as_intended(self):
        b = SPECS[P + 's1x_r32']
        want = {'s1x_r32_scg': ({'steps'}, {'shortcut'}), 's1x_r32_scd': (set(), {'shortcut'}),
                's1x_r32_tinc': (set(), {'tin_coda'}), 's1x_r32_notout': (set(), {'final_t'})}
        for t, (top, inner) in want.items():
            a = SPECS[P + t]
            self.assertEqual({k for k in set(a) | set(b) if k != 'dotrec' and a.get(k) != b.get(k)}, top, t)
            self.assertEqual({k for k in set(a['dotrec']) | set(b['dotrec'])
                              if a['dotrec'].get(k) != b['dotrec'].get(k)}, inner, t)
        self.assertEqual(SPECS[P + 's1x_r32_scg']['dotrec']['shortcut']['tap_grad'], True)
        self.assertEqual(SPECS[P + 's1x_r32_scd']['dotrec']['shortcut']['tap_grad'], False)

    def test_keep_s_keeps_the_backprop_window(self):
        m, path = build('s1x_r32_scg')
        l1, c1, g1 = core_calls(m, path, self.x, (2, 4))  # depth 6: taps in no-grad passes 1-2, gradient in 3-6
        self.assertEqual(c1, sorted(list(range(6)) * 4 + [1, 4]))  # four passes of six blocks + the two taps
        m.f = dict(m.f, shortcut=dict(m.f['shortcut'], keep_s=False))
        l2, c2, g2 = core_calls(m, path, self.x, (2, 4))
        self.assertEqual(c2, sorted(list(range(6)) + [1, 4]))  # L257's detach: only the final pass
        self.assertAlmostEqual(l1, l2, places=5)  # same forward

    def test_tap_gradient_off_detaches_the_taps(self):
        m, path = build('s1x_r32_scd')
        l1, c1, _ = core_calls(m, path, self.x, (3, 1))
        self.assertEqual(c1, list(range(6)))  # no backward through the tapped applications
        m.f = dict(m.f, shortcut=dict(m.f['shortcut'], tap_grad=True))
        l2, c2, _ = core_calls(m, path, self.x, (3, 1))
        self.assertEqual(c2, sorted(list(range(6)) + [1, 4]))
        self.assertAlmostEqual(l1, l2, places=5)

    def test_taps_inside_the_backprop_window(self):
        for t, tg in (('s1x_r32_scg', True), ('s1x_r32_scd', False)):
            m, path = build(t)
            loss, calls, _ = core_calls(m, path, self.x, (0, 5))  # depth 5, every pass with gradient (failed before)
            self.assertTrue(loss == loss)
            self.assertEqual(calls, sorted(list(range(6)) * 5), t)  # taps share the main path's applications
            m.eval()
            m.eval_mode = dict(steps=5)
            with torch.no_grad():
                ev = float(m.token_losses(self.x, path).mean())
            self.assertAlmostEqual(ev, loss, places=4)  # training and evaluation forwards agree

    def test_shortcut_eval_equals_plain_below_min_depth(self):
        base, path = build('s1x_r32')
        sc, path2 = build('s1x_r32_scg')
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(base.parameters(), sc.parameters())))
        base.eval()
        sc.eval()
        with torch.no_grad():
            for r in (1, 2, 3, 5):
                base.eval_mode = sc.eval_mode = dict(steps=r)
                lb, ls = base.token_losses(self.x, path), sc.token_losses(self.x, path2)
                (self.assertTrue if r < 3 else self.assertFalse)(torch.allclose(lb, ls), r)

    def test_tin_coda_starts_as_dot_and_learns_the_gate(self):
        base, path = build('s1x_r32')
        tc, path2 = build('s1x_r32_tinc')
        names = {n for n, _ in tc.named_parameters()} - {n for n, _ in base.named_parameters()}
        self.assertEqual(names, {'tin_coda_g'})
        tc.load_state_dict(base.state_dict(), strict=False)
        base.eval()
        tc.eval()
        with torch.no_grad():
            for r in (1, 3):
                base.eval_mode = tc.eval_mode = dict(steps=r)
                self.assertTrue(torch.allclose(base.token_losses(self.x, path), tc.token_losses(self.x, path2), atol=1e-6))
        _, _, g = core_calls(tc, path2, self.x, (2, 3))
        self.assertGreater(float(g['tin_coda_g'].abs().sum()), 0.)
        tc.eval()
        tc.eval_mode = dict(steps=4)
        with torch.no_grad():
            tc.tin_coda_g.fill_(0.5)
            a = tc.token_losses(self.x, path2)
            tc.tin_coda_g.zero_()
            self.assertFalse(torch.allclose(a, tc.token_losses(self.x, path2)))

    def test_tout_tap_loop1_into_tout(self):
        base, path = build('s1x_r32')
        tt, path2 = build('s1x_r32_sct')
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(base.parameters(), tt.parameters())))
        base.eval()
        tt.eval()
        with torch.no_grad():
            for r in (1, 2, 4):
                base.eval_mode = tt.eval_mode = dict(steps=r)
                lb, lt = base.token_losses(self.x, path), tt.token_losses(self.x, path2)
                (self.assertTrue if r < 2 else self.assertFalse)(torch.allclose(lb, lt), r)
        # loop 1 outside the window: its six blocks get a second backward through the tap only
        l1, c1, _ = core_calls(tt, path2, self.x, (3, 1))
        self.assertEqual(c1, sorted(list(range(6)) * 2))
        tt.f = dict(tt.f, tout_tap=dict(tt.f['tout_tap'], grad=False))
        l2, c2, _ = core_calls(tt, path2, self.x, (3, 1))
        self.assertEqual(c2, list(range(6)))
        self.assertAlmostEqual(l1, l2, places=5)  # same forward
        tt.f = dict(tt.f, tout_tap=dict(tt.f['tout_tap'], grad=True))
        l3, c3, _ = core_calls(tt, path2, self.x, (0, 3))  # loop 1 inside the window: no extra pass
        self.assertEqual(c3, sorted(list(range(6)) * 3))
        tt.eval()
        tt.eval_mode = dict(steps=3)
        with torch.no_grad():
            self.assertAlmostEqual(float(tt.token_losses(self.x, path2).mean()), l3, places=4)
        with self.assertRaises(ValueError):
            sc, p3 = build('s1x_r32_scg', tout_tap=dict(alpha=1., min_depth=2))
            sc.eval()
            sc.eval_mode = dict(steps=3)
            sc.token_losses(self.x, p3)

    def test_s1_every_starts_as_dot(self):
        base, path = build('s1x_r32')
        se, path2 = build('s1x_r32_s1e')
        self.assertEqual({n for n, _ in se.named_parameters()} - {n for n, _ in base.named_parameters()}, {'s1_every_g'})
        se.load_state_dict(base.state_dict(), strict=False)
        base.eval()
        se.eval()
        with torch.no_grad():
            for r in (1, 3):
                base.eval_mode = se.eval_mode = dict(steps=r)
                self.assertTrue(torch.allclose(base.token_losses(self.x, path), se.token_losses(self.x, path2), atol=1e-6))
            se.s1_every_g.fill_(0.5)
            base.eval_mode = se.eval_mode = dict(steps=1)
            self.assertTrue(torch.allclose(base.token_losses(self.x, path), se.token_losses(self.x, path2), atol=1e-6))
            base.eval_mode = se.eval_mode = dict(steps=3)
            self.assertFalse(torch.allclose(base.token_losses(self.x, path), se.token_losses(self.x, path2)))
            se.s1_every_g.zero_()
        _, calls, g = core_calls(se, path2, self.x, (3, 2))  # loop 1 before the window keeps its own graph
        self.assertEqual(calls, sorted(list(range(6)) * 3))
        self.assertGreater(float(g['s1_every_g'].abs()), 0.)

    def test_traj_builds_and_trains_at_huginn_depth(self):
        m, path = build('s1x_r32_traj')
        loss, calls, g = core_calls(m, path, self.x, (25, 8))
        self.assertTrue(loss == loss and g['traj_wq'].abs().sum() >= 0)

    def test_no_tout_trains(self):
        m, path = build('s1x_r32_notout')
        self.assertFalse(m.final_t)
        loss, calls, g = core_calls(m, path, self.x, (2, 2))
        self.assertTrue(loss == loss and calls)


if __name__ == '__main__':
    unittest.main()


class TestL262d(unittest.TestCase):
    x = torch.randint(0, 1000, (2, 64))

    def test_traj_keep_equals_full_when_it_keeps_every_state(self):
        full, path = build('s1x_r32_traj')
        kept, _ = build('s1x_r32_traj', traj_keep=64)
        kept.load_state_dict(full.state_dict())
        for m in (full, kept):
            m.eval()
        with torch.no_grad():
            for r in (1, 3, 6):
                full.eval_mode = kept.eval_mode = dict(steps=r)
                self.assertTrue(torch.allclose(full.token_losses(self.x, path), kept.token_losses(self.x, path), atol=1e-6))
        l1, _, _ = core_calls(full, path, self.x, (3, 3))
        l2, _, _ = core_calls(kept, path, self.x, (3, 3))
        self.assertAlmostEqual(l1, l2, places=5)

    def test_traj_keep_subset_trains_and_matches_eval(self):
        m, path = build('s1x_r32_traj', traj_keep=2)
        full, _ = build('s1x_r32_traj')
        m.load_state_dict(full.state_dict())
        with torch.no_grad():
            for x in (m, full):
                x.eval()
                x.eval_mode = dict(steps=1)
            self.assertTrue(torch.allclose(m.token_losses(self.x, path), full.token_losses(self.x, path), atol=1e-6))
            m.eval_mode = full.eval_mode = dict(steps=6)
            self.assertFalse(torch.allclose(m.token_losses(self.x, path), full.token_losses(self.x, path)))
        loss, calls, g = core_calls(m, path, self.x, (4, 2))  # depth 6: keeps s_1, s_2 and s_6
        self.assertEqual(m._traj_t, [1, 2, 6])
        m.eval()
        m.eval_mode = dict(steps=6)
        with torch.no_grad():
            self.assertAlmostEqual(float(m.token_losses(self.x, path).mean()), loss, places=4)
