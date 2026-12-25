"""SCM (signed critical momentum between loops; 25 Dec council): spec, the damping formula, exactness at g = 0, the
linear-map convergence rate, R <= 3 unchanged, and the gradient reaching theta."""
import math
import unittest

import torch

from efficient_llm.warm_order.loop_screen import SPECS
from tests.test_dot_l262 import P, build

A, B = 'tr_r32b8_scm_2x', 'tr_r32b8_eqw2_2x'


def mu_of(lam):
    return lam / (1 + math.sqrt(1 - lam)) ** 2


class TestSCM(unittest.TestCase):
    def test_spec(self):
        a, b = SPECS[P + A], SPECS[P + B]
        diff = {k for k in set(a['dotrec']) | set(b['dotrec']) if a['dotrec'].get(k) != b['dotrec'].get(k)}
        self.assertEqual(diff, {'scm'})
        self.assertEqual(a['dotrec']['scm'], {})
        self.assertEqual(a['steps'], b['steps'])
        a4, b4 = SPECS[P + 'tr_r32b8_scm'], SPECS[P + 'tr_r32b8_eqw2']
        self.assertEqual(a4['steps'], b4['steps'])
        self.assertEqual(a4['dotrec'], dict(b4['dotrec'], scm={}))

    def test_m16_specs(self):
        b = SPECS[P + 'tr_r32b8_eqw2']
        m, mp = SPECS[P + 'tr_m16b8_eqt_2x'], SPECS[P + 'tr_m16b8_p1q1fz_eqt_2x']
        self.assertEqual(m['dotrec'], dict(b['dotrec'], mean_recurrence=15))
        self.assertEqual(mp['dotrec'], dict(b['dotrec'], mean_recurrence=15, depth_p1=.01, p1_freeze_loop=True))
        self.assertEqual((m['steps'], mp['steps']), (53696, 54144))
        self.assertEqual(SPECS[P + 'tr_r32b8_p1q1fz_eqt']['dotrec'], dict(b['dotrec'], depth_p1=.01, p1_freeze_loop=True))
        m12, m12p = SPECS[P + 'tr_m12b8_eqt_2x'], SPECS[P + 'tr_m12b8_p1q1fz_eqt_2x']
        self.assertEqual(m12['dotrec'], dict(b['dotrec'], mean_recurrence=11))
        self.assertEqual(m12p['dotrec'], dict(b['dotrec'], mean_recurrence=11, depth_p1=.01, p1_freeze_loop=True))
        self.assertEqual((m12['steps'], m12p['steps']), (62464, 62912))
        e3, e3x = SPECS[P + 'tr_m4b2_eqt_2x'], SPECS[P + 'tr_m4b2_eqtx_2x']
        self.assertEqual(e3x['dotrec'], e3['dotrec'])
        self.assertEqual((e3['steps'], e3x['steps']), (159104, 139712))
        b4, fz = SPECS[P + 'tr_m4b4_eqt_2x'], SPECS[P + 'tr_m4b2fz_eqtx_2x']
        self.assertEqual(b4['dotrec'], dict(e3['dotrec'], backprop=4))
        self.assertEqual(fz['dotrec'], dict(e3['dotrec'], p1_freeze_loop=True))
        self.assertEqual((b4['steps'], fz['steps']), (115776, 139712))
        m2, m8 = SPECS[P + 'tr_m2b2_eqt_2x'], SPECS[P + 'tr_m8b2_eqt_2x']
        self.assertEqual(m2['dotrec'], dict(e3['dotrec'], mean_recurrence=2))
        self.assertEqual(m8['dotrec'], dict(e3['dotrec'], mean_recurrence=8))
        self.assertEqual((m2['steps'], m8['steps']), (170752, 109504))
        self.assertEqual((e3['dotrec']['mean_recurrence'], e3['dotrec']['backprop'], e3['dotrec'].get('depth_p1')), (4, 2, None))

    def test_critical_damping(self):
        # z^2 - lam (1 + mu) z + lam mu = 0 has a double root of modulus |1 - sqrt(1 - lam)| < |lam| for lam in (-1, 1)
        for lam in (-.75, -.6, -.3, -.05, .05, .3, .58, .75):
            mu = mu_of(lam)
            b, c = -lam * (1 + mu), lam * mu
            disc = b * b - 4 * c
            self.assertAlmostEqual(disc, 0., places=12)
            self.assertAlmostEqual(abs(-b / 2), abs(1 - math.sqrt(1 - lam)), places=12)
            self.assertLess(abs(1 - math.sqrt(1 - lam)), abs(lam))
            self.assertEqual(mu > 0, lam > 0)  # Nesterov-like for lam > 0, averaging (negative momentum) for lam < 0

    def _linear(self, lam, g, R):
        m, path = build(B)
        m.eval()
        m._recur = lambda s, e, pos, segments, a=None, *d, **kw: lam * s  # F(x) = lam x, fixed point 0
        m._out = lambda s, e, pos, segments, a=None: s
        m.eval_mode = dict(steps=R, scm_g=g) if g is not None else dict(steps=R)
        x = torch.randint(0, 1000, (1, 16))
        with torch.no_grad():
            return m.hidden(x, path).double().norm().item(), m

    def test_linear_rate(self):
        for lam in (.6, -.6):
            for R in (1, 2, 3):  # the first three passes are plain DOT
                self.assertEqual(self._linear(lam, 1., R)[0], self._linear(lam, None, R)[0])
            e0 = self._linear(lam, None, 0)[0]
            plain, scm = self._linear(lam, None, 14)[0], self._linear(lam, 1., 14)[0]
            self.assertAlmostEqual(plain / e0, abs(lam) ** 14, delta=1e-3 * abs(lam) ** 14)
            r = abs(1 - math.sqrt(1 - lam))
            self.assertLess(scm, plain * .05, lam)  # scalar recursion: 0.024 (lam 0.6), 0.0009 (lam -0.6) of plain
            # the measured late ratio approaches the double root's rate (1 + 1/t) r
            s13, s14 = self._linear(lam, 1., 13)[0], self._linear(lam, 1., 14)[0]
            self.assertLess(s14 / s13, 1.25 * r)
            self.assertGreater(s14 / s13, .9 * r)
        _, m = self._linear(.6, 1., 0)
        m.eval_mode = dict(steps=8, scm_g=1., scm_record=True)
        x = torch.randint(0, 1000, (1, 16))
        with torch.no_grad():
            m.hidden(x, None)
        ts = [t for t, _, _ in m._scm_rec]
        self.assertEqual(ts, list(range(3, 9)))
        for t, lam_hat, c in m._scm_rec:
            self.assertTrue(torch.allclose(lam_hat, torch.full_like(lam_hat, .6), atol=1e-3), t)
            self.assertTrue(torch.allclose(c, torch.ones_like(c), atol=1e-3), t)

    def test_g0_exact_and_eval_override(self):
        m, path = build(B)
        m.eval()
        x = torch.randint(0, 1000, (2, 40))
        out = {}
        with torch.no_grad():
            for R in (3, 6):
                for g in (None, 0., .5):
                    m.eval_mode = dict(steps=R) if g is None else dict(steps=R, scm_g=g)
                    out[R, g] = m.token_losses(x, path)
        for R in (3, 6):
            self.assertTrue(torch.equal(out[R, None], out[R, 0.]), R)
        self.assertTrue(torch.equal(out[3, None], out[3, .5]))  # R <= 3: no momentum yet
        self.assertFalse(torch.equal(out[6, None], out[6, .5]))

    def test_train_start_equals_plain_and_theta_learns(self):
        x = torch.randint(0, 1000, (2, 40))
        for steps, theta_grad in (((0, 3), False), ((2, 4), True), ((20, 8), True)):
            res = {}
            for arm in (B, A):
                m, path = build(arm)
                m.train()
                m.train_steps = steps
                loss = m.token_losses(x, path).mean()
                m.zero_grad(set_to_none=True)
                loss.backward()
                m.train_steps = None
                res[arm] = (float(loss), m)
            self.assertEqual(res[A][0], res[B][0], steps)  # tanh(0) = 0: the forward equals plain DOT
            g = res[A][1].scm_theta.grad
            if theta_grad:
                self.assertIsNotNone(g, steps)
                self.assertGreater(abs(float(g)), 0., steps)
            else:
                self.assertTrue(g is None or float(g) == 0., steps)
            core_a = res[A][1].blocks[1].attn.qkv.weight.grad if hasattr(res[A][1].blocks[1], 'attn') else None
            if core_a is not None:
                self.assertTrue(torch.equal(core_a, res[B][1].blocks[1].attn.qkv.weight.grad), steps)

    def test_theta_gradient_matches_finite_difference(self):
        # the whole forward inside the window (n = 0): d loss / d theta from autograd equals the finite difference
        x = torch.randint(0, 1000, (2, 40))
        m, path = build(A)
        m.train()
        m.train_steps = (0, 6)
        with torch.no_grad():
            m.scm_theta.fill_(.3)
        loss = m.token_losses(x, path).mean()
        m.zero_grad(set_to_none=True)
        loss.backward()
        ga = float(m.scm_theta.grad)
        h, ls = 1e-2, []
        for d in (h, -h):
            with torch.no_grad():
                m.scm_theta.fill_(.3 + d)
            m.train_steps = (0, 6)  # grad enabled: the training forward (a no-grad call takes the evaluation path)
            ls.append(float(m.token_losses(x, path).mean().detach()))
        fd = (ls[0] - ls[1]) / (2 * h)
        self.assertNotEqual(ga, 0.)
        self.assertAlmostEqual(ga, fd, delta=.05 * abs(fd) + 1e-6)

    def test_eval_rules(self):
        m, path = build(B)
        m.eval()
        x = torch.randint(0, 1000, (2, 40))
        out = {}
        with torch.no_grad():
            for rule in ('critical', 'abs', 'aitken'):
                m.eval_mode = dict(steps=6, scm_g=.5, scm_rule=rule)
                out[rule] = m.token_losses(x, path)
            m.eval_mode = dict(steps=6, scm_g=.5, scm_rule='bad')
            with self.assertRaises(ValueError):
                m.token_losses(x, path)
        self.assertFalse(torch.equal(out['critical'], out['aitken']))
        self.assertTrue(all(torch.isfinite(v).all() for v in out.values()))

    def test_optimizer_group(self):
        m, _ = build(A)
        names = [n for n, _ in m.named_parameters()]
        self.assertIn('scm_theta', names)
        self.assertEqual(m.scm_theta.ndim, 0)
        self.assertEqual(float(m.scm_theta), 0.)


if __name__ == '__main__':
    unittest.main()
