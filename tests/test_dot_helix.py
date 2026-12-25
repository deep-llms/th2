"""G2 / Helical-RoPE ('helix'): zero-init equals the plain recurrence, pass 1 never moves, delta learns (AdamW), and the
evaluation overrides (pi / yarn at R <= 8 unchanged; freeze; off) behave."""
import unittest

import torch

from efficient_llm.warm_order.loop_screen import SPECS
from tests.test_dot_l262 import P, build

E3, HX = 'tr_m4b2_eqtx_2x', 'tr_m4b2_helix_eqtx_2x'


def deltas(m):
    return [b.self_attn.helix_delta for b in (m.blocks[1], m.blocks[2], *m.core_extra)]


class TestHelix(unittest.TestCase):
    def test_spec(self):
        self.assertEqual(SPECS[P + HX]['dotrec'], dict(SPECS[P + E3]['dotrec'], helix=dict()))
        self.assertEqual(SPECS[P + HX]['steps'], 133184)

    def test_zero_init_pass1_and_overrides(self):
        x = torch.randint(0, 1000, (2, 40))
        m, path = build(HX)
        e, _ = build(E3)
        self.assertEqual(sum(d.numel() for d in deltas(m)), 6 * m.c.heads * (m.c.head_dim // 2))
        sd = {k_.replace('.self_attn.base.', '.self_attn.'): v for k_, v in m.state_dict().items() if 'helix_delta' not in k_}
        e.load_state_dict(sd, strict=True)  # the wrapped model holds exactly E3's tensors plus the deltas
        m.eval()
        e.eval()
        with torch.no_grad():
            for R in (1, 4, 12):
                m.eval_mode = e.eval_mode = dict(steps=R)
                self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))
            for d in deltas(m):
                d.uniform_(-0.3, 0.3)
            m.eval_mode = e.eval_mode = dict(steps=1)
            self.assertTrue(torch.equal(m.token_losses(x, path), e.token_losses(x, path)))  # pass 1: no phase
            res = {}
            for R in (6, 16):
                for nm, ev in (('abs', {}), ('pi', dict(helix_mode=('pi', 8))), ('yarn', dict(helix_mode=('yarn', 8, 1., 4.))),
                               ('fz', dict(helix_freeze=8)), ('off', dict(helix_off=True))):
                    m.eval_mode = dict(steps=R, **ev)
                    res[nm, R] = m.token_losses(x, path)
            e.eval_mode = dict(steps=6)
            self.assertFalse(torch.equal(res['abs', 6], e.token_losses(x, path)))
            for nm in ('pi', 'yarn', 'fz'):
                self.assertTrue(torch.equal(res[nm, 6], res['abs', 6]))  # within the reference range: unchanged
                self.assertFalse(torch.equal(res[nm, 16], res['abs', 16]))
            self.assertTrue(torch.equal(res['off', 6], e.token_losses(x, path)))
            self.assertTrue(all(torch.isfinite(v).all() for v in res.values()))

    def test_gradient_and_optimizer(self):
        x = torch.randint(0, 1000, (2, 40))
        m, path = build(HX)
        m.train()
        m.train_steps = (2, 2)
        m.token_losses(x, path).mean().backward()
        self.assertTrue(all(float(d.grad.abs().sum()) > 0 for d in deltas(m)))
        opt = m._muon_optimizer(1e-3)
        kinds = {id(p): g['kind'] for g in opt.param_groups for p in g['params']}
        for d in deltas(m):
            self.assertEqual(kinds[id(d)], 'adamw')


class TestTrainLossPath(unittest.TestCase):
    def test_train_loss(self):  # the pool's qualification calls train_loss, which collects pop_aux from loop_mods
        m, path = build(HX)
        m.train()
        loss = m.train_loss(torch.randint(0, 1000, (2, 40)), path, 0, 100)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))


if __name__ == '__main__':
    unittest.main()
