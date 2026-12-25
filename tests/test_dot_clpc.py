"""G3 / CLPC-Tin ('clpc'): zero-init gate = the plain recurrence at every depth, r1 never sees the errors, the gate and
then the rank-64 predictor get gradients, the parameters go to AdamW, and deep runs stay finite."""
import unittest

import torch

from efficient_llm.warm_order.loop_screen import SPECS
from tests.test_dot_l262 import P, build

E3, CL = 'tr_m4b2_eqtx_2x', 'tr_m4b2_clpc_eqtx_2x'


class TestCLPC(unittest.TestCase):
    def test_spec(self):
        self.assertEqual(SPECS[P + CL]['dotrec'], dict(SPECS[P + E3]['dotrec'], clpc=dict(rank=64, eta_ref=8, accum='ema', pred_loss=1.)))
        self.assertEqual(SPECS[P + CL]['steps'], 135680)

    def test_zero_gate_equals_plain_and_r1_untouched(self):
        x = torch.randint(0, 1000, (2, 40))
        m, path = build(CL)
        e, _ = build(E3)
        with torch.no_grad():
            for mm in (m, e):
                mm.eval()
            for R in (1, 3, 12):
                m.eval_mode = e.eval_mode = dict(steps=R)
                self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))
            m.clpc_g.fill_(0.5)
            m.eval_mode = e.eval_mode = dict(steps=1)
            self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))  # pass 1 has no error yet
            m.eval_mode = e.eval_mode = dict(steps=3)
            self.assertFalse(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))
            m.eval_mode = dict(steps=32)
            self.assertTrue(torch.isfinite(m.token_losses(x, path)).all())

    def test_eval_ablations(self):
        x = torch.randint(0, 1000, (3, 40))
        m, path = build(CL)
        e, _ = build(E3)
        m.eval()
        e.eval()
        with torch.no_grad():
            m.clpc_g.fill_(0.5)
            out = {}
            for abl in (None, 'zero_pred', 'perm_pred', 'g0'):
                m.eval_mode = dict(steps=6, clpc_cos=True, **({} if abl is None else dict(clpc_ablate=abl)))
                out[abl] = m.token_losses(x, path)
            self.assertEqual(len(m._clpc_cos), 5)
            e.eval_mode = dict(steps=6)
            self.assertTrue(torch.equal(out['g0'], e.token_losses(x, path)))
            self.assertFalse(torch.equal(out[None], out['zero_pred']))
            self.assertFalse(torch.equal(out[None], out['perm_pred']))

    def test_gradients_and_optimizer(self):
        x = torch.randint(0, 1000, (2, 40))
        m, path = build(CL)
        m.train()
        loss = None
        for step in range(40):  # a training step with depth >= 2 (the sampler decides; find one)
            m.zero_grad()
            loss = m.train_loss(x, path, step, 100)
            if m._last_r >= 2:
                break
        self.assertGreaterEqual(m._last_r, 2)
        loss.backward()
        self.assertGreater(float(m.clpc_g.grad.abs().sum()), 0.)  # the gate learns from the NLL
        self.assertGreater(float(m.clpc_A.grad.abs().sum()), 0.)  # the predictor from its own loss
        self.assertGreater(float(m.clpc_B.grad.abs().sum()), 0.)
        # the predictor loss reaches only A, B: with g = 0 the body's gradient equals plain E3's
        e, _ = build(E3)
        e.load_state_dict({k_: v for k_, v in m.state_dict().items() if not k_.startswith('clpc_')}, strict=True)
        e.train()
        m.zero_grad()
        e.zero_grad()
        m.train_loss(x, path, step, 100).backward()
        e.train_loss(x, path, step, 100).backward()
        for (nm, pm), (_, pe) in zip([(n_, p_) for n_, p_ in m.named_parameters() if not n_.startswith('clpc_')],
                                     e.named_parameters()):
            if pe.grad is not None:
                self.assertTrue(torch.allclose(pm.grad, pe.grad, atol=1e-6), nm)
        opt = m._muon_optimizer(1e-3)
        kinds = {id(p): g['kind'] for g in opt.param_groups for p in g['params']}
        for p in (m.clpc_A, m.clpc_B, m.clpc_g):
            self.assertEqual(kinds[id(p)], 'adamw')


if __name__ == '__main__':
    unittest.main()
