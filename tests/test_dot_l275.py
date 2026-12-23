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
