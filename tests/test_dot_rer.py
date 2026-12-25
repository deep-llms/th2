"""C6 RER: zero-init output equals the plain recurrence, pass 1 never moves, the residual energy never grows and the
total evidence stays <= 1 (Codex's bound), causal (a suffix change leaves the prefix), gradients reach every projection."""
import unittest

import torch

from efficient_llm.warm_order.loop_screen import SPECS
from tests.test_dot_l262 import P, build

E3, RR = 'tr_m4b2_eqtx_2x', 'tr_m4b2_rer_eqtx_2x'


class TestRER(unittest.TestCase):
    def test_all(self):
        self.assertEqual(SPECS[P + RR]['dotrec'], dict(SPECS[P + E3]['dotrec'], rer=dict(rank=32)))
        x = torch.randint(0, 1000, (2, 96))
        m, path = build(RR)
        e, _ = build(E3)
        e.load_state_dict({k_: v for k_, v in m.state_dict().items() if not k_.startswith('rer_')}, strict=True)
        m.eval()
        e.eval()
        with torch.no_grad():
            for R in (1, 4, 12):
                m.eval_mode = e.eval_mode = dict(steps=R)
                self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))
            m.rer_Wo.normal_(0, 0.05)
            m.eval_mode = e.eval_mode = dict(steps=1)
            self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))
            rec = []
            m.eval_mode = dict(steps=16, rer_rec=rec)
            y = m.token_losses(x, path)
            self.assertTrue(torch.isfinite(y).all())
            energies = [r_.mean().item() for _, r_, _ in rec]
            self.assertTrue(all(b <= a + 1e-5 for a, b in zip(energies, energies[1:])), energies)
            total_b = sum(b_ for _, _, b_ in rec)
            self.assertLessEqual(float(total_b.max()), 1.0 + 1e-4)
            # causality: change the suffix, the prefix losses stay
            x2 = x.clone()
            cut = 60  # tokens after position cut change; the scored columns whose target lies at or before cut must not
            x2[:, cut + 1:] = torch.randint(0, 1000, (2, 96 - cut - 1))
            m.eval_mode = dict(steps=16)
            y2 = m.token_losses(x2, path)
            k = cut - m.c.prefix + 1
            self.assertGreater(k, 10)
            self.assertEqual(float((y[:, :k] - y2[:, :k]).abs().max()), 0.)
            self.assertGreater(float((y[:, k + 2:] - y2[:, k + 2:]).abs().max()), 0.)
            for ev in (dict(rer_off=True), dict(rer_freeze=8), dict(rer_r1=True), dict(rer_q1=True)):
                m.eval_mode = dict(steps=16, **ev)
                self.assertTrue(torch.isfinite(m.token_losses(x, path)).all())
        m.train()
        m.train_steps = (2, 2)
        m.token_losses(x, path).mean().backward()
        for nm in ('rer_Wq', 'rer_Wk', 'rer_Wv', 'rer_Wo'):
            self.assertGreater(float(getattr(m, nm).grad.abs().sum()), 0., nm)
        opt = m._muon_optimizer(1e-3)
        kinds = {id(p): g['kind'] for g in opt.param_groups for p in g['params']}
        for nm in ('rer_Wq', 'rer_Wk', 'rer_Wv', 'rer_Wo'):
            self.assertEqual(kinds[id(getattr(m, nm))], 'adamw', nm)


if __name__ == '__main__':
    unittest.main()
