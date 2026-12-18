"""L253: entrance detach, two-pass window with exit detach, identity exit - with the truncated / full windows."""
import unittest

import torch

from tests.test_dot_l243 import small
from tests.test_dot_l252 import grads

P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'


class TestL253(unittest.TestCase):
    x = torch.randint(0, 1000, (2, 48))

    def test_build_and_steps(self):
        for t in ('tr_m4b1_detin', 'tr_m4full_detin', 'tr_m4b2_detout', 'tr_m4b1_normc', 'tr_m4full_normc', 'tr_m4b2'):
            m = small(t)
            n, k = m.sample_steps(7)
            self.assertEqual(k, min(2 if 'b2' in t else 1, n + k), t)

    def test_entrance_detach_cuts_only_the_entrance_path(self):
        a, e = small('tr_m4full'), small('tr_m4full_detin')
        with torch.no_grad():
            for m in (a, e):
                m.eval_mode = dict(steps=3)
            self.assertTrue(torch.equal(a.token_losses(self.x, (0, 1, 2, 3)), e.token_losses(self.x, (0, 1, 2, 3))))
        ga, ge = grads(a, 'tr_m4full', self.x, (0, 3)), grads(e, 'tr_m4full_detin', self.x, (0, 3))
        for n in ga:
            if n.startswith('translators.0.') and ga[n] is not None:
                self.assertTrue(torch.allclose(ga[n], ge[n], atol=1e-6, rtol=1e-5), n)  # T_in's own weights unchanged
        pre = [n for n in ga if n.startswith('blocks.0.') and ga[n] is not None]
        self.assertTrue(any(not torch.allclose(ga[n], ge[n], atol=1e-7) for n in pre))
        self.assertTrue(all(float(ge[n].abs().sum()) > 0 for n in pre))

    def test_identity_exit_has_no_exit_matrix(self):
        m = small('tr_m4b1_normc')
        names = [n for n, _ in m.named_parameters()]
        self.assertTrue(any(n.startswith('tout_alt_e') for n in names))
        self.assertFalse(any(n.startswith('translators.1.') for n in names))

    def test_two_pass_detout_matches_two_pass_forward(self):
        a, c = small('tr_m4b2'), small('tr_m4b2_detout')
        with torch.no_grad():
            for m in (a, c):
                m.eval_mode = dict(steps=4)
            self.assertTrue(torch.equal(a.token_losses(self.x, (0, 1, 2, 3)), c.token_losses(self.x, (0, 1, 2, 3))))


if __name__ == '__main__':
    unittest.main()
