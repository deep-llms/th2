"""Depth rotation ('loop_rot'): zero-init equals the plain recurrence, omega gets a gradient, the rotation is orthogonal,
and the test-time PI / YaRN overrides leave depths within the reference range unchanged."""
import unittest

import torch

from efficient_llm.warm_order.loop_screen import SPECS
from tests.test_dot_l262 import P, build

E3, ROT, ROTR, ROTG = 'tr_m4b2_eqtx_2x', 'tr_m4b2_rot_eqtx_2x', 'tr_m4b2_rotr_eqtx_2x', 'tr_m4b2_rotg2_eqtx_2x'


class TestLoopRot(unittest.TestCase):
    def test_specs(self):
        e, r = SPECS[P + E3], SPECS[P + ROT]
        self.assertEqual(r['dotrec'], dict(e['dotrec'], loop_rot=dict(init='zero')))
        self.assertEqual(r['steps'], e['steps'])

    def test_zero_init_equals_plain_and_learns(self):
        x = torch.randint(0, 1000, (2, 40))
        out = {}
        for arm in (E3, ROT):
            m, path = build(arm)
            m.eval()
            m.eval_mode = dict(steps=6)
            with torch.no_grad():
                out[arm] = m.token_losses(x, path)
        self.assertTrue(torch.equal(out[E3], out[ROT]))
        m, path = build(ROT)
        m.train()
        m.train_steps = (2, 2)
        loss = m.token_losses(x, path).mean()
        loss.backward()
        self.assertIsNotNone(m.loop_rot_w.grad)
        self.assertGreater(float(m.loop_rot_w.grad.abs().sum()), 0.)

    def test_rope_init_rotates_and_overrides(self):
        m, path = build(ROTR)
        m.eval()
        x = torch.randint(0, 1000, (2, 40))
        res = {}
        with torch.no_grad():
            for R in (4, 16):
                for mode in (None, ('pi', 8), ('yarn', 8, 1., 32.)):
                    m.eval_mode = dict(steps=R) if mode is None else dict(steps=R, rot_scale=mode)
                    res[R, mode] = m.token_losses(x, path)
        # within the reference range (R <= 8) PI and YaRN change nothing; beyond it they do
        self.assertTrue(torch.equal(res[4, None], res[4, ('pi', 8)]))
        self.assertTrue(torch.equal(res[4, None], res[4, ('yarn', 8, 1., 32.)]))
        self.assertFalse(torch.equal(res[16, None], res[16, ('pi', 8)]))
        self.assertTrue(all(torch.isfinite(v).all() for v in res.values()))
        # the rope-init model differs from the plain one
        e, _ = build(E3)
        e.eval()
        e.eval_mode = dict(steps=4)
        with torch.no_grad():
            self.assertFalse(torch.equal(e.token_losses(x, path), res[4, None]))

    def test_group_decay_form(self):
        m, path = build(ROTG)
        self.assertEqual(tuple(m.loop_rot_z.shape), (2,))
        self.assertAlmostEqual(float(torch.sigmoid(m.loop_rot_z[0])), 0.99, places=5)
        self.assertEqual(m.loop_rot_from, 2)
        x = torch.randint(0, 1000, (2, 40))
        e, _ = build(E3)
        with torch.no_grad():
            m.loop_rot_z.fill_(30.)  # decay 1, theta 0: identical to plain E3
            for mm in (m, e):
                mm.eval()
                mm.eval_mode = dict(steps=5)
            self.assertTrue(torch.allclose(m.token_losses(x, path), e.token_losses(x, path), atol=1e-5))
            m.loop_rot_z.fill_(0.)  # decay 0.5 from pass 2 on: differs at R >= 2 but not at R = 1
            m.eval_mode = dict(steps=1)
            e.eval_mode = dict(steps=1)
            self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))
            m.eval_mode = dict(steps=3)
            e.eval_mode = dict(steps=3)
            self.assertFalse(torch.allclose(m.token_losses(x, path), e.token_losses(x, path)))
        m.train()
        m.loop_rot_z.data.fill_(4.6)
        m.train_steps = (2, 2)
        m.token_losses(x, path).mean().backward()
        self.assertGreater(float(m.loop_rot_z.grad.abs().sum()), 0.)
        self.assertGreater(float(m.loop_rot_w.grad.abs().sum()), 0.)

    def test_geo_spectrum(self):
        import math
        for arm in (ROTG, P + 'tr_m4b2_rotgeo_eqtx_2x'):
            m, path = build(arm.replace(P, ''))
            om = m.loop_rot_omega
            self.assertAlmostEqual(float(om[0]), 1.5 * math.pi, places=4)
            self.assertAlmostEqual(float(om[-1]), math.pi / 32, places=5)
            self.assertEqual(float(m.loop_rot_w.abs().sum()), 0.)
        self.assertIsNone(m.loop_rot_z)
        e, _ = build(E3)
        x = torch.randint(0, 1000, (2, 40))
        with torch.no_grad():
            for mm in (m, e):
                mm.eval()
                mm.eval_mode = dict(steps=5)
            self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))  # delta 0: exactly E3
            m.loop_rot_w.fill_(0.3)
            m.eval_mode = dict(steps=24, rot_scale=('yarn', 8, 1., 4.))
            y = m.token_losses(x, path)
            m.eval_mode = dict(steps=24, rot_scale=('pi', 8))
            self.assertFalse(torch.equal(y, m.token_losses(x, path)))  # with fast planes YaRN differs from PI

    def test_budget_override(self):
        m, path = build(ROTR)
        m.eval()
        x = torch.randint(0, 1000, (2, 40))
        with torch.no_grad():
            m.eval_mode = dict(steps=8)
            a = m.token_losses(x, path)
            m.eval_mode = dict(steps=8, rot_scale=('pi', 8), rot_budget=32)  # 8 passes with the 32-pass angles
            b = m.token_losses(x, path)
        self.assertFalse(torch.equal(a, b))

    def test_eval_probes_dyarn_rdc(self):
        m, path = build(E3)
        m.eval()
        x = torch.randint(0, 1000, (2, 40))
        rank = torch.linspace(0, 1, m.c.d)
        with torch.no_grad():
            m.eval_mode = dict(steps=5)
            b5 = m.token_losses(x, path)
            m.eval_mode = dict(steps=16)
            b16 = m.token_losses(x, path)
            for ev in (dict(dyarn=(0.5, 6., rank)), dict(rdc=(0.2, 6))):
                m.eval_mode = dict(steps=5, **ev)
                self.assertTrue(torch.equal(m.token_losses(x, path), b5))  # R <= 6 / before pass 7: unchanged
                m.eval_mode = dict(steps=16, **ev)
                y = m.token_losses(x, path)
                self.assertTrue(torch.isfinite(y).all())
                self.assertFalse(torch.equal(y, b16))
            m.eval_mode = dict(steps=16, rdc=(0., 6))
            self.assertTrue(torch.allclose(m.token_losses(x, path), b16, atol=1e-6))  # alpha 0 = the plain anchor
            m.eval_mode = dict(steps=16, dyarn=(0., 6., rank))  # gamma 0: no stretch
            self.assertTrue(torch.equal(m.token_losses(x, path), b16))
        m.train()
        m.eval_mode = dict(rdc=(0.2, 6))
        m.train_steps = (2, 2)
        m.token_losses(x, path).mean().backward()  # training ignores the evaluation-only probes


if __name__ == '__main__':
    unittest.main()
