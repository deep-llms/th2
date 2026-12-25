"""G5 SN-BP2: the forward is unchanged (training loss and evaluation identical to E3 on the same weights), only the
gradient of the first window pass is rescaled, and short steps (n = 0) are untouched."""
import unittest

import torch

from efficient_llm.warm_order.loop_screen import SPECS
from tests.test_dot_l262 import P, build

E3, SN = 'tr_m4b2_eqtx_2x', 'tr_m4b2_snbp_eqtx_2x'


class TestSNBP(unittest.TestCase):
    def test_forward_same_gradient_differs(self):
        self.assertEqual(SPECS[P + SN]['dotrec'], dict(SPECS[P + E3]['dotrec'], snbp=dict()))
        x = torch.randint(0, 1000, (2, 40))
        m, path = build(SN)
        e, _ = build(E3)
        e.load_state_dict(m.state_dict(), strict=True)
        for mm in (m, e):
            mm.train()
        grads = {}
        for nm, mm, steps in (('sn', m, (3, 2)), ('e3', e, (3, 2)), ('sn0', m, (0, 2)), ('e30', e, (0, 2))):
            mm.zero_grad()
            mm.train_steps = steps
            loss = mm.token_losses(x, path).mean()
            loss.backward()
            grads[nm] = (float(loss), torch.cat([p.grad.flatten() for p in mm.blocks[1].parameters() if p.grad is not None]))
        self.assertAlmostEqual(grads['sn'][0], grads['e3'][0], places=6)
        self.assertFalse(torch.allclose(grads['sn'][1], grads['e3'][1]))
        self.assertTrue(torch.allclose(grads['sn0'][1], grads['e30'][1]))  # n = 0: no bridge
        self.assertGreaterEqual(m._snbp_alpha, 1.0)
        m.eval()
        e.eval()
        with torch.no_grad():
            m.eval_mode = e.eval_mode = dict(steps=8)
            self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))


if __name__ == '__main__':
    unittest.main()
