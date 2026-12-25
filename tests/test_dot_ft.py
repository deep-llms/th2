"""Fine-tune support: the schedule restarts at a fraction of the plateau peak, and a static angle scaling equals the
explicit evaluation override at that budget (in training and evaluation alike)."""
import unittest

import torch

import scripts.loop_screen_study as loop
from efficient_llm.warm_order.loop_screen import lr_at
from tests.test_dot_l262 import build


class TestFT(unittest.TestCase):
    def test_ft_lr(self):
        peak = 1e-3
        vals = [loop.ft_lr(s, 100, peak, 10, .5) for s in range(100)]
        self.assertAlmostEqual(vals[9], peak)
        self.assertAlmostEqual(vals[30], peak)
        self.assertLess(vals[99], peak * .05)
        self.assertAlmostEqual(lr_at(500_000, 1_000_000), 6e-4)

    def test_static_scale(self):
        m, path = build('tr_m4b2_rotgeo_eqtx_2x')
        m.eval()
        x = torch.randint(0, 1000, (2, 40))
        with torch.no_grad():
            m.loop_rot_w.uniform_(-0.3, 0.3)
            m.eval_mode = dict(steps=8, rot_scale=('yarn', 8, .25, 1.), rot_budget=16)
            ref = m.token_losses(x, path)
            saved = m.f['loop_rot']
            m.f['loop_rot'] = dict(saved, static=('yarn', 8, .25, 1., 16))  # restored below (f may be the shared spec)
            try:
                m.eval_mode = dict(steps=8)
                self.assertTrue(torch.equal(m.token_losses(x, path), ref))
                m.eval_mode = dict(steps=8, rot_nostatic=True)
                self.assertFalse(torch.equal(m.token_losses(x, path), ref))
            finally:
                m.f['loop_rot'] = saved


if __name__ == '__main__':
    unittest.main()
