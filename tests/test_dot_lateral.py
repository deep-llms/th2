"""G6 Lateral-DOT: zero-init equals the plain recurrence, pass 1 never moves, the gate learns (AdamW), controls behave."""
import unittest

import torch

from efficient_llm.warm_order.loop_screen import SPECS
from tests.test_dot_l262 import P, build

E3, LT = 'tr_m4b2_eqtx_2x', 'tr_m4b2_lat_eqtx_2x'


class TestLateral(unittest.TestCase):
    def test_all(self):
        self.assertEqual(SPECS[P + LT]['dotrec'], dict(SPECS[P + E3]['dotrec'], lateral=dict()))
        x = torch.randint(0, 1000, (2, 40))
        m, path = build(LT)
        e, _ = build(E3)
        e.load_state_dict({k_: v for k_, v in m.state_dict().items() if not k_.startswith('lat_')}, strict=True)
        self.assertEqual(m.lat_g.numel(), 6 * m.c.d)
        m.eval()
        e.eval()
        with torch.no_grad():
            for R in (1, 4, 12):
                m.eval_mode = e.eval_mode = dict(steps=R)
                self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))
            m.lat_g.normal_(0, 0.1)
            m.eval_mode = e.eval_mode = dict(steps=1)
            self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))
            m.eval_mode = e.eval_mode = dict(steps=3)
            self.assertFalse(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))
            m.eval_mode = dict(steps=16, lat_off=True)
            e.eval_mode = dict(steps=16)
            self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))
            m.eval_mode = dict(steps=16)
            a_ = m.token_losses(x, path)
            m.eval_mode = dict(steps=16, lat_freeze=8)
            self.assertFalse(torch.equal(a_, m.token_losses(x, path)))
            self.assertTrue(torch.isfinite(a_).all())
        m.train()
        m.train_steps = (2, 2)
        m.token_losses(x, path).mean().backward()
        self.assertGreater(float(m.lat_g.grad.abs().sum()), 0.)
        opt = m._muon_optimizer(1e-3)
        kinds = {id(p): g['kind'] for g in opt.param_groups for p in g['params']}
        self.assertEqual(kinds[id(m.lat_g)], 'adamw')


if __name__ == '__main__':
    unittest.main()
