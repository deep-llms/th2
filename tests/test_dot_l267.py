"""L267: a separate depth-1 T_out trained by the fused one-loop loss; sct + tinc together (plain r32 recipe)."""
import unittest

import torch

from efficient_llm.warm_order.loop_screen import SPECS
from tests.test_dot_l262 import P, build, core_calls


class TestL267(unittest.TestCase):
    x = torch.randint(0, 1000, (2, 64))

    def test_specs(self):
        a, b = SPECS[P + 's1x_r32_fx1r'], SPECS[P + 's1x_r32_fx1']
        self.assertEqual({k for k in set(a['dotrec']) | set(b['dotrec']) if a['dotrec'].get(k) != b['dotrec'].get(k)},
                         {'tout_r1'})
        self.assertEqual(a['steps'], b['steps'])
        c, d = SPECS[P + 's1x_r32_sctinc'], SPECS[P + 's1x_r32']
        self.assertEqual({k for k in set(c['dotrec']) | set(d['dotrec']) if c['dotrec'].get(k) != d['dotrec'].get(k)},
                         {'tin_coda', 'tout_tap'})

    def test_tout_r1_starts_as_dot_and_only_reads_depth_one(self):
        base, path = build('s1x_r32_fx1')
        m, path2 = build('s1x_r32_fx1r')
        m.load_state_dict(base.state_dict(), strict=False)
        m.tout_r1.load_state_dict(m.translators[len(m.translators) - 1].state_dict())
        base.eval()
        m.eval()
        with torch.no_grad():
            for r in (1, 3):
                base.eval_mode = m.eval_mode = dict(steps=r)
                self.assertTrue(torch.allclose(base.token_losses(self.x, path), m.token_losses(self.x, path2), atol=1e-6))
            for p_ in m.tout_r1.parameters():
                p_.add_(0.05 * torch.randn_like(p_))
            m.eval_mode = base.eval_mode = dict(steps=1)
            self.assertFalse(torch.allclose(base.token_losses(self.x, path), m.token_losses(self.x, path2)))
            m.eval_mode = base.eval_mode = dict(steps=3)
            self.assertTrue(torch.allclose(base.token_losses(self.x, path), m.token_losses(self.x, path2), atol=1e-6))

    def test_fused_training_trains_both_readouts(self):
        base, path = build('s1x_r32_fx1')
        m, path2 = build('s1x_r32_fx1r')
        m.load_state_dict(base.state_dict(), strict=False)
        m.tout_r1.load_state_dict(m.translators[len(m.translators) - 1].state_dict())
        losses = []
        for mod, pth in ((base, path), (m, path2)):
            mod.train()
            mod.train_steps = (3, 2)
            loss = mod.train_loss(self.x, pth, 5, 1000)
            mod.zero_grad(set_to_none=True)
            loss.backward()
            mod.train_steps = None
            losses.append(float(loss))
        self.assertAlmostEqual(losses[0], losses[1], places=5)  # same start
        g1 = sum(float(p_.grad.abs().sum()) for p_ in m.tout_r1.parameters() if p_.grad is not None)
        gT = sum(float(p_.grad.abs().sum()) for p_ in m.translators[len(m.translators) - 1].parameters()
                 if p_.grad is not None)
        self.assertGreater(g1, 0.)
        self.assertGreater(gT, 0.)

    def test_sct_plus_tinc(self):
        base, path = build('s1x_r32')
        m, path2 = build('s1x_r32_sctinc')
        m.load_state_dict(base.state_dict(), strict=False)
        base.eval()
        m.eval()
        with torch.no_grad():
            base.eval_mode = m.eval_mode = dict(steps=1)  # sct off below depth 2, tinc gate 0
            self.assertTrue(torch.allclose(base.token_losses(self.x, path), m.token_losses(self.x, path2), atol=1e-6))
            base.eval_mode = m.eval_mode = dict(steps=3)
            self.assertFalse(torch.allclose(base.token_losses(self.x, path), m.token_losses(self.x, path2)))
        loss, calls, g = core_calls(m, path2, self.x, (3, 2))
        self.assertTrue(loss == loss and float(g['tin_coda_g'].abs().sum()) > 0)


if __name__ == '__main__':
    unittest.main()
