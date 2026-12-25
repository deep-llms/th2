"""G7 CQP-Attn: zero-init equals the plain recurrence, pass 1 never moves, beta learns (AdamW), and the controls behave."""
import unittest

import torch

from efficient_llm.warm_order.loop_screen import SPECS
from tests.test_dot_l262 import P, build

E3, CQ = 'tr_m4b2_eqtx_2x', 'tr_m4b2_cqp_eqtx_2x'


def thetas(m):
    return [b.self_attn.cqp_theta for b in (m.blocks[1], m.blocks[2], *m.core_extra)]


class TestCQP(unittest.TestCase):
    def test_all(self):
        self.assertEqual(SPECS[P + CQ]['dotrec'], dict(SPECS[P + E3]['dotrec'], cqp=dict()))
        x = torch.randint(0, 1000, (2, 40))
        m, path = build(CQ)
        e, _ = build(E3)
        self.assertEqual(sum(t.numel() for t in thetas(m)), 36)
        e.load_state_dict({k_.replace('.self_attn.base.', '.self_attn.'): v for k_, v in m.state_dict().items()
                           if 'cqp_theta' not in k_}, strict=True)
        m.eval()
        e.eval()
        with torch.no_grad():
            for R in (1, 4, 12):
                m.eval_mode = e.eval_mode = dict(steps=R)
                self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))
            for t in thetas(m):
                t.fill_(0.6)
            m.eval_mode = e.eval_mode = dict(steps=1)
            self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))
            res = {}
            for nm, ev in (('abs', {}), ('off', dict(cqp_off=True)), ('fz', dict(cqp_freeze=8)), ('mu', dict(cqp_mu=.5)),
                           ('dir', dict(cqp_dir=True)), ('scale', dict(cqp_scale=True))):
                m.eval_mode = dict(steps=16, **ev)
                res[nm] = m.token_losses(x, path)
            e.eval_mode = dict(steps=16)
            self.assertTrue(torch.equal(res['off'], e.token_losses(x, path)))
            for nm in ('fz', 'mu', 'dir', 'scale'):
                self.assertFalse(torch.equal(res[nm], res['abs']), nm)
            self.assertTrue(all(torch.isfinite(v).all() for v in res.values()))
        m.train()
        m.train_steps = (2, 2)
        m.token_losses(x, path).mean().backward()
        self.assertTrue(all(float(t.grad.abs().sum()) > 0 for t in thetas(m)))
        opt = m._muon_optimizer(1e-3)
        kinds = {id(p): g['kind'] for g in opt.param_groups for p in g['params']}
        self.assertTrue(all(kinds[id(t)] == 'adamw' for t in thetas(m)))


class TestTrainLossPath(unittest.TestCase):
    def test_train_loss(self):  # the pool's qualification calls train_loss, which collects pop_aux from loop_mods
        m, path = build(CQ)
        m.train()
        loss = m.train_loss(torch.randint(0, 1000, (2, 40)), path, 0, 100)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))


if __name__ == '__main__':
    unittest.main()
