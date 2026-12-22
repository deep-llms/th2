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


class TestL269(unittest.TestCase):
    x = torch.randint(0, 1000, (2, 64))

    def test_r1_iso_keeps_the_one_loop_loss_out_of_the_core(self):
        m, path = build('s1x_r32_fx1ri')
        m.train()
        m.train_steps = (3, 2)
        m._fuse_r1 = True
        tl = m.token_losses(torch.cat([self.x, self.x], 0), path)
        m._fuse_r1 = False
        m.train_steps = None
        m.zero_grad(set_to_none=True)
        tl[:self.x.shape[0]].mean().backward()  # the one-loop half only
        core = [m.blocks[0], m.blocks[1], m.blocks[2], *m.core_extra]
        self.assertTrue(all(p_.grad is None or float(p_.grad.abs().sum()) == 0. for b in core for p_ in b.parameters()))
        self.assertGreater(sum(float(p_.grad.abs().sum()) for p_ in m.tout_r1.parameters() if p_.grad is not None), 0.)
        base, _ = build('s1x_r32_fx1r')  # without isolation the core does get that gradient
        base.load_state_dict(m.state_dict())
        base.train()
        base.train_steps = (3, 2)
        base._fuse_r1 = True
        tl2 = base.token_losses(torch.cat([self.x, self.x], 0), path)
        base._fuse_r1 = False
        base.train_steps = None
        self.assertTrue(torch.allclose(tl, tl2, atol=1e-6))  # same forward
        tl2[:self.x.shape[0]].mean().backward()
        self.assertGreater(sum(float(p_.grad.abs().sum()) for p_ in base.blocks[1].parameters() if p_.grad is not None), 0.)

    def test_budget_cond_starts_as_dot_and_separates_depth_buckets(self):
        base, path = build('s1x_r32_p1q50')
        m, path2 = build('s1x_q50_bud')
        m.load_state_dict(base.state_dict(), strict=False)
        base.eval()
        m.eval()
        with torch.no_grad():
            for r in (1, 3, 8):
                base.eval_mode = m.eval_mode = dict(steps=r)
                self.assertTrue(torch.allclose(base.token_losses(self.x, path), m.token_losses(self.x, path2), atol=1e-6))
            m.bud_in[0].add_(0.3)
            m.bud_out[0].add_(0.3)
            base.eval_mode = m.eval_mode = dict(steps=1)
            self.assertFalse(torch.allclose(base.token_losses(self.x, path), m.token_losses(self.x, path2)))
            base.eval_mode = m.eval_mode = dict(steps=3)  # bucket 2: unchanged
            self.assertTrue(torch.allclose(base.token_losses(self.x, path), m.token_losses(self.x, path2), atol=1e-6))
        loss, calls, g = core_calls(m, path2, self.x, (0, 1))
        self.assertGreater(float(g['bud_in'][0].abs().sum()), 0.)
        self.assertEqual(float(g['bud_in'][3:].abs().sum()), 0.)

    def test_tilt_with_separate_depth_one_readout(self):
        m, path = build('s1x_q50_r1t')
        m.eval()
        m.eval_mode = dict(steps=1)
        with torch.no_grad():
            a = m.token_losses(self.x, path)
            for p_ in m.tout_r1.parameters():
                p_.add_(0.05 * torch.randn_like(p_))
            self.assertFalse(torch.allclose(a, m.token_losses(self.x, path)))
        loss, calls, g = core_calls(m, path, self.x, (0, 1))  # a one-loop step trains tout_r1
        self.assertGreater(sum(float(v.abs().sum()) for k, v in g.items() if k.startswith('tout_r1.')), 0.)


class TestL270(unittest.TestCase):
    x = torch.randint(0, 1000, (2, 64))

    def _pair(self, t):
        base, path = build('s1x_r32')
        m, path2 = build(t)
        m.load_state_dict(base.state_dict(), strict=False)
        base.eval()
        m.eval()
        return base, path, m, path2

    def _same(self, base, path, m, path2, r):
        base.eval_mode = m.eval_mode = dict(steps=r)
        with torch.no_grad():
            return torch.allclose(base.token_losses(self.x, path), m.token_losses(self.x, path2), atol=1e-6)

    def test_tinc_off_at_depth_one(self):
        base, path, m, path2 = self._pair('s1x_r32_tinc1')
        with torch.no_grad():
            m.tin_coda_g.fill_(0.5)
        self.assertTrue(self._same(base, path, m, path2, 1))
        self.assertFalse(self._same(base, path, m, path2, 3))

    def test_tin_tap_inside_tout(self):
        base, path, m, path2 = self._pair('s1x_r32_tinT')
        self.assertTrue(self._same(base, path, m, path2, 1))
        self.assertFalse(self._same(base, path, m, path2, 3))
        loss, calls, g = core_calls(m, path2, self.x, (2, 3))
        self.assertTrue(loss == loss)

    def test_s1_gate_after_tout(self):
        base, path, m, path2 = self._pair('s1x_r32_sctg')
        for r in (1, 3):
            self.assertTrue(self._same(base, path, m, path2, r))  # zero-init gate
        with torch.no_grad():
            m.s1_gate_g.fill_(0.5)
        for r in (1, 3):
            self.assertFalse(self._same(base, path, m, path2, r))
        with torch.no_grad():
            m.s1_gate_g.zero_()
        loss, calls, g = core_calls(m, path2, self.x, (3, 2))  # loop 1 before the window keeps its own graph
        self.assertEqual(calls, sorted(list(range(6)) * 3))
        self.assertGreater(float(g['s1_gate_g'].abs().sum()), 0.)


class TestL271(unittest.TestCase):
    x = torch.randint(0, 1000, (2, 64))

    def test_spec_and_params(self):
        a, b = SPECS[P + 's1x_r32_elrd'], SPECS[P + 's1x_r32']
        self.assertEqual({k for k in set(a['dotrec']) | set(b['dotrec']) if a['dotrec'].get(k) != b['dotrec'].get(k)},
                         {'elr_delta'})
        base, _ = build('s1x_r32')
        m, _ = build('s1x_r32_elrd')
        d = m.c.d
        extra = sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in base.parameters())
        self.assertEqual(extra, d * d + 2 * d)

    def test_update_rule_at_init(self):
        m, path = build('s1x_r32_elrd')
        m.eval()
        s = torch.randn(2, 64, m.c.d)
        e = torch.randn(2, 64, m.c.d)
        pos = torch.arange(64).expand(2, 64)
        wb, m.elr_wb = m.elr_wb, None
        with torch.no_grad():
            h = m._recur(s, e, pos, None, loop=1)  # 'replace' (the plain update)
            m.elr_wb = wb
            y = m._recur(s, e, pos, None, loop=1)
        beta = float(torch.nn.functional.softplus(torch.zeros(()))) * 0.5
        self.assertAlmostEqual(beta, 0.34657, places=4)
        self.assertTrue(torch.allclose(y, s + beta * (h - s), atol=1e-4))

    def test_gate_trains_in_the_window(self):
        m, path = build('s1x_r32_elrd')
        loss, calls, g = core_calls(m, path, self.x, (3, 2))
        self.assertEqual(calls, sorted(list(range(6)) * 2))
        for n in ('elr_wb.weight', 'elr_wb.bias', 'elr_gamma'):
            self.assertGreater(float(g[n].abs().sum()), 0., n)


class TestL274(unittest.TestCase):
    x = torch.randint(0, 1000, (2, 64))

    def test_detached_tap_gives_loop_one_no_gradient(self):
        a, b = SPECS[P + 's1x_r32_sctd'], SPECS[P + 's1x_r32_sct']
        self.assertEqual(a['dotrec']['tout_tap'], dict(b['dotrec']['tout_tap'], grad=False))
        m, path = build('s1x_r32_sct')
        _, calls, _ = core_calls(m, path, self.x, (3, 2))
        self.assertEqual(calls, sorted(list(range(6)) * 3))  # the window's 2 loops + loop 1's own graph
        m2, path2 = build('s1x_r32_sctd')
        m2.load_state_dict(m.state_dict())
        _, calls2, _ = core_calls(m2, path2, self.x, (3, 2))
        self.assertEqual(calls2, sorted(list(range(6)) * 2))  # the window only
        m.eval(), m2.eval()
        m.eval_mode = m2.eval_mode = dict(steps=4)
        with torch.no_grad():
            self.assertTrue(torch.allclose(m.token_losses(self.x, path), m2.token_losses(self.x, path2), atol=1e-6))
