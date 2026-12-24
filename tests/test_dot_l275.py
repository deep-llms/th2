"""L275: the one-loop step tilt only late in training (depth_p1_from) and small whole-run tilts; L276 eval extrapolation."""
import unittest

import torch

from efficient_llm.warm_order.loop_screen import SPECS
from tests.test_dot_l262 import P, build

B = 'tr_r32b8_eqw2'


def sampled_depths(m, path, steps, total):
    m.token_losses = lambda x, path=None, **kw: torch.zeros(1, 4, requires_grad=True)  # stub: only the sampler runs
    x = torch.randint(0, 1000, (1, 8))
    out = []
    for st in steps:
        m.train_loss(x, path, st, total)
        out.append(m._last_r)
    return out


class TestL275(unittest.TestCase):
    def test_specs(self):
        b = SPECS[P + B]
        want = {'tr_r32b8_lt125h_eqt': (76928, .5, .875), 'tr_r32b8_lt125f_eqt': (81344, 1., .875),
                'tr_r32b8_p1q5_eqt': (76096, .05, None), 'tr_r32b8_p1q10_eqt': (79488, .1, None)}
        for t, (st, p1, fr) in want.items():
            a = SPECS[P + t]
            self.assertEqual(a['steps'], st, t)
            diff = {k for k in set(a['dotrec']) | set(b['dotrec']) if a['dotrec'].get(k) != b['dotrec'].get(k)}
            self.assertEqual(diff, {'depth_p1'} | ({'depth_p1_from'} if fr else set()), t)
            self.assertEqual(a['dotrec']['depth_p1'], p1)
            self.assertEqual(a['dotrec'].get('depth_p1_from'), fr)

    def test_late_tilt_only_after_the_start_step(self):
        m, path = build('tr_r32b8_lt125f_eqt')
        total = 1000
        early = sampled_depths(m, path, range(0, 60), total)
        late = sampled_depths(m, path, range(875, 935), total)
        self.assertTrue(all(r == 1 for r in late))
        self.assertLess(sum(r == 1 for r in early), 5)  # the deep sampler alone (almost never one loop)
        m2, path2 = build('tr_r32b8_lt125h_eqt')
        late2 = sampled_depths(m2, path2, range(875, 1000), total)
        self.assertTrue(30 < sum(r == 1 for r in late2) < 95)  # about half

    def test_small_whole_run_tilt(self):
        m, path = build('tr_r32b8_p1q10_eqt')
        d = sampled_depths(m, path, range(0, 1000), 1000)
        self.assertTrue(60 < sum(r == 1 for r in d) < 140)


class TestL276(unittest.TestCase):
    def test_extrapolation_is_eval_only_and_zero_is_identity(self):
        m, path = build('tr_r32b8_eqw2')
        m.eval()
        x = torch.randint(0, 1000, (2, 48))
        with torch.no_grad():
            m.eval_mode = dict(steps=3)
            base = m.token_losses(x, path)
            m.eval_mode = dict(steps=3, extrap=0.)
            self.assertTrue(torch.allclose(base, m.token_losses(x, path), atol=1e-6))
            m.eval_mode = dict(steps=3, extrap=.5)
            self.assertFalse(torch.allclose(base, m.token_losses(x, path)))
            m.eval_mode = dict(steps=1)
            b1 = m.token_losses(x, path)
            m.eval_mode = dict(steps=1, extrap=.5)
            self.assertTrue(torch.allclose(b1, m.token_losses(x, path), atol=1e-6))  # r = 1 unchanged


class TestL277(unittest.TestCase):
    x = torch.randint(0, 1000, (2, 48))

    def _pair(self, t):
        base, path = build(B)
        m, path2 = build(t)
        m.load_state_dict(base.state_dict(), strict=False)
        return base, path, m, path2

    def _eq(self, base, path, m, path2, r, prog):
        base.eval(), m.eval()
        base.eval_mode = m.eval_mode = dict(steps=r)
        m.train_progress = prog
        with torch.no_grad():
            return torch.allclose(base.token_losses(self.x, path), m.token_losses(self.x, path2), atol=1e-6)

    def test_specs(self):
        b = SPECS[P + B]['dotrec']
        a = SPECS[P + 'tr_r32b8_sctL_eqt']
        self.assertEqual(a['dotrec']['tout_tap'], {'alpha': .1, 'min_depth': 2, 'grad': True, 'from': .875})
        self.assertEqual({k for k in set(a['dotrec']) | set(b) if a['dotrec'].get(k) != b.get(k)}, {'tout_tap'})
        c = SPECS[P + 'tr_r32b8_tincL_eqt']
        self.assertEqual({k for k in set(c['dotrec']) | set(b) if c['dotrec'].get(k) != b.get(k)},
                         {'tin_coda', 'tin_coda_scale', 'tin_coda_from'})
        self.assertEqual((a['steps'], c['steps']), (72576, 72960))

    def test_sct_late_off_before_the_window_on_after(self):
        base, path, m, path2 = self._pair('tr_r32b8_sctL_eqt')
        self.assertTrue(self._eq(base, path, m, path2, 3, .5))  # off before 87.5%
        self.assertFalse(self._eq(base, path, m, path2, 3, .9))  # on after
        self.assertTrue(self._eq(base, path, m, path2, 1, .9))  # R = 1 unchanged (min_depth 2)
        del m.train_progress
        self.assertFalse(self._eq(base, path, m, path2, 3, 1.))  # a loaded model (no progress) has it on
        from tests.test_dot_l262 import core_calls
        m.train_progress = .5
        _, calls, _ = core_calls(m, path2, self.x, (3, 2))
        self.assertEqual(calls, sorted(list(range(6)) * 2))  # off: no own graph for loop 1
        m.train_progress = .9
        _, calls, _ = core_calls(m, path2, self.x, (3, 2))
        self.assertEqual(calls, sorted(list(range(6)) * 3))  # on: loop 1 keeps its own graph

    def test_tinc_late_scaled(self):
        base, path, m, path2 = self._pair('tr_r32b8_tincL_eqt')
        with torch.no_grad():
            m.tin_coda_g.fill_(.5)
        self.assertTrue(self._eq(base, path, m, path2, 3, .5))  # off before the window
        self.assertFalse(self._eq(base, path, m, path2, 3, .9))
        full, pf = build('s1x_r32_tinc')  # scale 1 with g = 0.05 must equal scale 0.1 with g = 0.5
        full.load_state_dict(base.state_dict(), strict=False)
        with torch.no_grad():
            full.tin_coda_g.fill_(.05)
        full.eval(), m.eval()
        full.eval_mode = m.eval_mode = dict(steps=3)
        m.train_progress = .9
        with torch.no_grad():
            self.assertTrue(torch.allclose(full.token_losses(self.x, pf), m.token_losses(self.x, path2), atol=1e-5))
        from tests.test_dot_l262 import core_calls
        with torch.no_grad():
            m.tin_coda_g.zero_()
        m.train_progress = .5
        _, _, g = core_calls(m, path2, self.x, (3, 2))
        self.assertNotIn('tin_coda_g', g)  # no gradient before the window
        m.train_progress = .9
        _, _, g = core_calls(m, path2, self.x, (3, 2))
        self.assertGreater(float(g['tin_coda_g'].abs().sum()), 0.)


class TestL279(unittest.TestCase):
    def test_each_change_on_its_own(self):
        b = SPECS[P + B]['dotrec']
        want = {'tr_r32b8_sct01_eqt': ({'tout_tap'}, 70144), 'tr_r32b8_tinc01_eqt': ({'tin_coda', 'tin_coda_scale'}, 72960),
                'tr_r32b8_sctW_eqt': ({'tout_tap'}, 72576), 'tr_r32b8_tincW_eqt': ({'tin_coda', 'tin_coda_from'}, 72960),
                'tr_r32b8_lt125q5_eqt': ({'depth_p1', 'depth_p1_from'}, 73280)}
        for t, (keys, st) in want.items():
            a = SPECS[P + t]
            self.assertEqual({k for k in set(a['dotrec']) | set(b) if a['dotrec'].get(k) != b.get(k)}, keys, t)
            self.assertEqual(a['steps'], st, t)
        self.assertEqual(SPECS[P + 'tr_r32b8_sct01_eqt']['dotrec']['tout_tap'], {'alpha': .1, 'min_depth': 2, 'grad': True})
        self.assertEqual(SPECS[P + 'tr_r32b8_sctW_eqt']['dotrec']['tout_tap']['alpha'], 1.)
        self.assertNotIn('tin_coda_scale', SPECS[P + 'tr_r32b8_tincW_eqt']['dotrec'])

    def test_sct01_on_from_the_start_and_scaled(self):
        base, path = build(B)
        m, path2 = build('tr_r32b8_sct01_eqt')
        m.load_state_dict(base.state_dict(), strict=False)
        full, pf = build('tr_r32b8_sct_eqt')
        full.load_state_dict(base.state_dict(), strict=False)
        x = torch.randint(0, 1000, (2, 48))
        for mm in (base, m, full):
            mm.eval()
            mm.eval_mode = dict(steps=3)
        m.train_progress = 0.
        with torch.no_grad():
            lb, lm, lf = base.token_losses(x, path), m.token_losses(x, path2), full.token_losses(x, pf)
        self.assertFalse(torch.allclose(lb, lm))  # on at progress 0
        self.assertFalse(torch.allclose(lm, lf))  # 0.1 differs from 1


class TestL281L282(unittest.TestCase):
    def test_frozen_loop_map_on_one_loop_steps(self):
        m, path = build('tr_r32b8_p1q5fz_eqt')
        x = torch.randint(0, 1000, (2, 48))
        loop = [p_ for mod in (m.blocks[1], m.blocks[2], *m.core_extra, m.translators[0]) for p_ in mod.parameters()]
        rest = [p_ for p_ in m.blocks[0].parameters()] + [p_ for p_ in m.translators[-1].parameters()]
        m.train()
        one = next(st for st in range(2000) if __import__('torch').rand(1, generator=__import__('torch').Generator().manual_seed(271828 + st)).item() < .05)
        deep = next(st for st in range(2000) if __import__('torch').rand(1, generator=__import__('torch').Generator().manual_seed(271828 + st)).item() >= .05)
        for st, expect_loop in ((one, False), (deep, True)):
            m.zero_grad(set_to_none=True)
            loss = m.train_loss(x, path, st, 10000)
            loss.backward()
            self.assertEqual(m._last_r == 1, not expect_loop)
            has_loop = any(p_.grad is not None and float(p_.grad.abs().sum()) > 0 for p_ in loop)
            self.assertEqual(has_loop, expect_loop, st)
            self.assertTrue(any(p_.grad is not None and float(p_.grad.abs().sum()) > 0 for p_ in rest))
            self.assertTrue(all(p_.requires_grad for p_ in loop))  # restored

    def test_early_tilt_only(self):
        m, path = build('tr_r32b8_p1q5e50_eqt')
        from tests.test_dot_l275 import sampled_depths
        early = sampled_depths(m, path, range(0, 400), 1000)
        late = sampled_depths(m, path, range(500, 900), 1000)
        self.assertTrue(8 < sum(r == 1 for r in early) < 40)
        self.assertLess(sum(r == 1 for r in late), 3)


class TestL283(unittest.TestCase):
    def test_projected_one_loop_gradient(self):
        import torch as T
        m, path = build('tr_r32b8_p1q5pj_eqt')
        m.train()
        x = T.randint(0, 1000, (2, 48))
        one = next(st for st in range(2000) if T.rand(1, generator=T.Generator().manual_seed(271828 + st)).item() < .05)
        params = [q for q in m.parameters() if q.requires_grad]
        m.zero_grad(set_to_none=True)
        loss = m.train_loss(x, path, one, 10000)
        self.assertEqual(m._last_r, 1)
        loss.backward()
        g = [q.grad.detach().clone() if q.grad is not None else T.zeros_like(q) for q in params]
        self.assertGreater(m._proj_frac, 0.)
        self.assertLess(m._proj_frac, 1.)

        def grad_at(R):
            m.train_steps = (max(0, R - 8), min(R, 8))
            l = m.token_losses(x, path).mean()
            out = T.autograd.grad(l, params, allow_unused=True)
            m.train_steps = None
            return float(l), [T.zeros_like(q) if t is None else t for q, t in zip(params, out)]
        l1, g1 = grad_at(1)
        self.assertAlmostEqual(float(loss), l1, places=4)
        for R in (8, 32):
            _, gR = grad_at(R)
            for gi, gr in zip(g, gR):  # per tensor: orthogonal to the protected gradient
                self.assertLess(abs(float((gi * gr).sum())), 1e-4 * float(gi.norm() * gr.norm()) + 1e-12)
        self.assertGreater(sum(float((a * b).sum()) for a, b in zip(g, g1)), 0.)  # still a descent direction for L_1
        # deep steps: the same objective as the plain tilt
        deep = next(st for st in range(2000) if T.rand(1, generator=T.Generator().manual_seed(271828 + st)).item() >= .05)
        m2, _ = build('tr_r32b8_p1q5_eqt')
        m2.load_state_dict(m.state_dict()); m2.train()
        self.assertAlmostEqual(float(m.train_loss(x, path, deep, 10000)), float(m2.train_loss(x, path, deep, 10000)), places=5)


class TestL285(unittest.TestCase):
    def _grads(self, arm, st):
        import torch as T
        m, path = build(arm)
        m.train()
        T.manual_seed(0)
        x = T.randint(0, 1000, (2, 48))
        m.zero_grad(set_to_none=True)
        loss = m.train_loss(x, path, st, 10000)
        loss.backward()
        g = lambda mods: [p_.grad for mod in mods for p_ in mod.parameters()]
        return m, float(loss), g

    def test_iso_paths(self):
        import torch as T
        one = next(st for st in range(3000) if T.rand(1, generator=T.Generator().manual_seed(271828 + st)).item() < .05)
        _, l_ref, _ = self._grads('tr_r32b8_p1q5_eqt_2x', one)
        for arm, prelude_learns in (('tr_r32b8_p1q5iso1_eqt_2x', True), ('tr_r32b8_p1q5isop_eqt_2x', False)):
            m, l, g = self._grads(arm, one)
            self.assertEqual(m._last_r, 1)
            self.assertAlmostEqual(l, l_ref, places=5)  # same forward value as the plain tilt step
            loop = g((m.blocks[1], m.blocks[2], *m.core_extra))
            self.assertTrue(all(t is None for t in loop), arm)  # core: no gradient
            tin = [p_.grad for n_, p_ in m.translators[0].named_parameters()]
            self.assertTrue(all(t is None for t in tin), arm)  # T_in: no gradient
            pre = g((m.blocks[0],))
            self.assertEqual(any(t is not None and float(t.abs().sum()) > 0 for t in pre), prelude_learns, arm)
            for mods in ((m.translators[-1],), (m.blocks[3],)):
                self.assertTrue(any(t is not None and float(t.abs().sum()) > 0 for t in g(mods)), arm)  # T_out, coda learn
            self.assertIsNotNone(m.embed.weight.grad)  # the tied head still learns
            self.assertIsNone(m._iso1)

    def test_deep_steps_unchanged(self):
        import torch as T
        deep = next(st for st in range(3000) if T.rand(1, generator=T.Generator().manual_seed(271828 + st)).item() >= .05)
        _, l_ref, _ = self._grads('tr_r32b8_p1q5_eqt_2x', deep)
        for arm in ('tr_r32b8_p1q5iso1_eqt_2x', 'tr_r32b8_p1q5isop_eqt_2x'):
            m, l, g = self._grads(arm, deep)
            self.assertGreater(m._last_r, 1)
            self.assertAlmostEqual(l, l_ref, places=5)
            self.assertTrue(any(t is not None for t in g((m.blocks[1],))))
