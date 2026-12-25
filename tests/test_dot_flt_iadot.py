"""G8 FLT (Fourier-Laplace Tape) and G4 IA-DOT (Bregman anchor): zero-init gates equal the plain recurrence at every
depth, passes 1-3 (FLT) / 1 (IA-DOT) never move, the gates learn, AdamW, and the evaluation overrides behave."""
import unittest

import torch

from efficient_llm.warm_order.loop_screen import SPECS
from tests.test_dot_l262 import P, build

E3, FL, IA = 'tr_m4b2_eqtx_2x', 'tr_m4b2_flt_eqtx_2x', 'tr_m4b2_iadot_eqtx_2x'


class TestFLTIADOT(unittest.TestCase):
    def test_specs(self):
        self.assertEqual(SPECS[P + FL]['dotrec'], dict(SPECS[P + E3]['dotrec'], flt=dict()))
        self.assertEqual(SPECS[P + IA]['dotrec'], dict(SPECS[P + E3]['dotrec'], iadot=dict(eta_ref=8)))

    def _pair(self, arm):
        m, path = build(arm)
        e, _ = build(E3)
        e.load_state_dict({k_: v for k_, v in m.state_dict().items() if not k_.startswith(('flt_', 'ia_'))}, strict=True)
        m.eval()
        e.eval()
        return m, e, path

    def test_flt(self):
        x = torch.randint(0, 1000, (2, 40))
        m, e, path = self._pair(FL)
        om = m.flt_omega
        self.assertAlmostEqual(float(om[0]), 3.14159265 / 32, places=5)
        self.assertAlmostEqual(float(om[-1]), 3.14159265 / 2, places=5)
        with torch.no_grad():
            for R in (1, 5, 12):
                m.eval_mode = e.eval_mode = dict(steps=R)
                self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))
            m.flt_theta.fill_(0.5)
            m.eval_mode = e.eval_mode = dict(steps=1)  # pass 1 never reads the tape
            self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))
            m.eval_mode = e.eval_mode = dict(steps=2)  # active from pass 2 (d = s_1 - e)
            self.assertFalse(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))
            res = {}
            for nm, ev in (('abs', {}), ('yarn', dict(flt_mode=('yarn', 8, .25, 1.))), ('amp', dict(flt_mode=('yarnamp', 8, .25, 1.))),
                           ('pi', dict(flt_mode=('pi', 8))), ('fz', dict(flt_freeze=8)), ('hold', dict(flt_hold=8)),
                           ('off', dict(flt_off=True))):
                for R in (6, 16):
                    m.eval_mode = dict(steps=R, **ev)
                    res[nm, R] = m.token_losses(x, path)
            for nm in ('yarn', 'amp', 'pi', 'fz', 'hold'):
                self.assertTrue(torch.equal(res[nm, 6], res['abs', 6]), nm)
                self.assertFalse(torch.equal(res[nm, 16], res['abs', 16]), nm)
            self.assertFalse(torch.equal(res['yarn', 16], res['amp', 16]))
            e.eval_mode = dict(steps=16)
            self.assertTrue(torch.equal(res['off', 16], e.token_losses(x, path)))
            self.assertTrue(all(torch.isfinite(v).all() for v in res.values()))
            m.eval_mode = dict(steps=8, flt_mode=('yarn', 8, .25, 1.), flt_budget=32)  # L_{8 | yarn_32}
            self.assertFalse(torch.equal(m.token_losses(x, path), res['abs', 6]))

    def test_iadot(self):
        x = torch.randint(0, 1000, (2, 40))
        m, e, path = self._pair(IA)
        with torch.no_grad():
            for R in (1, 5, 12):
                m.eval_mode = e.eval_mode = dict(steps=R)
                self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))
            m.ia_g.fill_(0.5)
            m.eval_mode = e.eval_mode = dict(steps=1)
            self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))
            m.eval_mode = e.eval_mode = dict(steps=4)
            self.assertFalse(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))
            m.eval_mode = dict(steps=32)
            self.assertTrue(torch.isfinite(m.token_losses(x, path)).all())
            for ev in (dict(ia_memless=True), dict(ia_freeze=8), dict(ia_eta1=True)):
                m.eval_mode = dict(steps=16, **ev)
                self.assertTrue(torch.isfinite(m.token_losses(x, path)).all())
            m.eval_mode = dict(steps=16)
            a_ = m.token_losses(x, path)
            m.eval_mode = dict(steps=16, ia_memless=True)
            self.assertFalse(torch.equal(a_, m.token_losses(x, path)))
            m.eval_mode = dict(steps=12, ia_off=True)
            e.eval_mode = dict(steps=12)
            self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))

    def test_gradients_and_optimizer(self):
        x = torch.randint(0, 1000, (2, 40))
        for arm, names in ((FL, ('flt_theta',)), (IA, ('ia_g', 'ia_zeta'))):
            m, path = build(arm)
            m.train()
            m.train_steps = (3, 2)
            m.token_losses(x, path).mean().backward()
            first = getattr(m, names[0])
            self.assertGreater(float(first.grad.abs().sum()), 0., arm)
            opt = m._muon_optimizer(1e-3)
            kinds = {id(p): g['kind'] for g in opt.param_groups for p in g['params']}
            for nm in names:
                self.assertEqual(kinds[id(getattr(m, nm))], 'adamw')


if __name__ == '__main__':
    unittest.main()
