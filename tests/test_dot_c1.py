"""C1: the weights are 1 during warm-up (the loss equals E3's), afterwards they keep the depth row's mean (sum_g w / 4 = 1),
lie in [0.5, 1.5], and the table only updates the sampled depth's row."""
import unittest

import torch

from tests.test_dot_l262 import build

C1, E3 = 'tr_m4b2_c1_eqtx_2x', 'tr_m4b2_eqtx_2x'


class TestC1(unittest.TestCase):
    def test_all(self):
        x = torch.randint(0, 1000, (4, 64))
        m, path = build(C1)
        e, _ = build(E3)
        e.load_state_dict(m.state_dict(), strict=True)
        m.train()
        e.train()
        l1, l0 = float(m.train_loss(x, path, 3, 100)), float(e.train_loss(x, path, 3, 100))
        self.assertAlmostEqual(l1, l0, places=5)  # warm-up: weights 1
        self.assertEqual(float(m.c1_cnt.sum()), 1.)
        with torch.no_grad():
            m.c1_cnt.fill_(100)
            m.c1_M.copy_(torch.randn(4, 4) * 0.05)
        for d in range(4):
            w = m._c1_weights(d)
            self.assertAlmostEqual(float(w.mean()), 1.0, places=5)
            self.assertGreaterEqual(float(w.min()), 0.5 - 1e-5)
            self.assertLessEqual(float(w.max()), 1.5 + 1e-5)
        before = m.c1_M.clone()
        loss = m.train_loss(x, path, 7, 100)
        loss.backward()
        d = 0 if m._last_r <= 1 else 1 if m._last_r == 2 else 2 if m._last_r <= 4 else 3
        changed = [i for i in range(4) if not torch.equal(before[i], m.c1_M[i])]
        self.assertEqual(changed, [d])


if __name__ == '__main__':
    unittest.main()
