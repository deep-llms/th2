"""L258e: the fused one-loop branch (loop 1 once, one stacked readout) equals two separate forwards, values and gradients."""
import unittest

import torch

from efficient_llm.warm_order.loop_screen import native_path
from tests.test_dot_l243 import arm, small


def grads(m):
    return {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}


class TestL258e(unittest.TestCase):
    x = torch.randint(0, 1000, (4, 96))

    def test_fused_equals_separate(self):
        for nk in ((0, 2), (1, 2), (3, 2), (6, 2)):
            m, ref = small('tr_m4b2_fx1'), small('tr_m4b2')
            path = native_path(arm('tr_m4b2_fx1'))
            m.train(); ref.train()
            m.train_steps, m._fuse_r1 = nk, True
            tl = m.token_losses(torch.cat([self.x, self.x], 0), path)
            m._fuse_r1, m.train_steps = False, None
            (.5 * tl[4:].mean() + .5 * tl[:4].mean()).backward()
            ref.train_steps = (0, 1)
            l1 = ref.token_losses(self.x, path)
            ref.train_steps = nk
            lr = ref.token_losses(self.x, path)
            ref.train_steps = None
            (.5 * lr.mean() + .5 * l1.mean()).backward()
            self.assertTrue(torch.allclose(tl[:4], l1, atol=1e-5), nk)
            self.assertTrue(torch.allclose(tl[4:], lr, atol=1e-5), nk)
            gm, gr = grads(m), grads(ref)
            self.assertEqual(set(gm), set(gr), nk)
            for k in gm:
                self.assertTrue(torch.allclose(gm[k], gr[k], atol=1e-6, rtol=1e-4), (nk, k))

    def test_train_loss_depth_one_is_plain(self):
        m, ref = small('tr_m4b2_fx1'), small('tr_m4b2')
        m.train(); ref.train()
        one = next((s for s in range(3000) if sum(m.sample_steps(s)) == 1), None)
        if one is not None:
            a = m.train_loss(self.x, native_path(arm('tr_m4b2_fx1')), one, 1000)
            b = ref.train_loss(self.x, native_path(arm('tr_m4b2')), one, 1000)
            self.assertAlmostEqual(float(a), float(b), places=5)


if __name__ == '__main__':
    unittest.main()
