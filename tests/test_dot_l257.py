"""L257: direct shortcuts (variant A) from pass-1 block 2 and pass-2 block 5 into the final pass, on the mean-5 recipe."""
import unittest

import torch

from efficient_llm.warm_order.loop_screen import SPECS, native_path
from tests.test_dot_l243 import arm, small

P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'


def with_alpha(m, alpha):
    m.f = dict(m.f, shortcut=dict(m.f['shortcut'], alpha=alpha))
    return m


class TestL257(unittest.TestCase):
    x = torch.randint(0, 1000, (2, 48))

    def test_spec_matches_tr_m4b1_plus_shortcut(self):
        a, b = SPECS[P + 'tr_m4b1_sc_eqw2'], SPECS[P + 'tr_m4b1_eqw2']
        self.assertEqual({k for k in set(a) | set(b) if k != 'dotrec' and a.get(k) != b.get(k)}, set())
        diff = {k for k in set(a['dotrec']) | set(b['dotrec']) if a['dotrec'].get(k) != b['dotrec'].get(k)}
        self.assertEqual(diff, {'shortcut'})

    def test_forward(self):
        base, sc = small('tr_m4b1').eval(), small('tr_m4b1_sc').eval()
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(base.parameters(), sc.parameters())))
        with torch.no_grad():
            for r in (1, 2, 3, 4, 6):
                for m in (base, sc):
                    m.eval_mode = dict(steps=r)
                lb, ls = base.token_losses(self.x, native_path(arm('tr_m4b1'))), sc.token_losses(self.x, native_path(arm('tr_m4b1_sc')))
                if r < 3:
                    self.assertTrue(torch.equal(lb, ls), r)  # below min_depth: ordinary DOT
                else:
                    self.assertFalse(torch.allclose(lb, ls), r)  # the shortcut changes the forward at r >= 3
            with_alpha(sc, 0.)
            for r in (3, 5):
                for m in (base, sc):
                    m.eval_mode = dict(steps=r)
                self.assertTrue(torch.allclose(base.token_losses(self.x, (0, 1, 2, 3)), sc.token_losses(self.x, (0, 1, 2, 3)),
                                               atol=1e-6), r)  # alpha 0 reproduces ordinary DOT

    def test_training_matches_eval_forward_and_routes_gradients(self):
        sc = small('tr_m4b1_sc')
        core = [sc.blocks[1], sc.blocks[2], *sc.core_extra]
        calls = []
        hooks = [b.register_full_backward_hook(lambda mod, gi, go, j=j: calls.append(j)) for j, b in enumerate(core)]
        sc.train()
        sc.train_steps = (3, 1)  # depth 4: passes 1-3 without gradient, the final pass with gradient
        loss = sc.token_losses(self.x, native_path(arm('tr_m4b1_sc'))).mean()
        loss.backward()
        sc.train_steps = None
        for h in hooks:
            h.remove()
        # the final pass runs all six core blocks with gradient; the taps add block 2 (index 1) and block 5 (index 4)
        self.assertEqual(sorted(calls), sorted(list(range(6)) + [1, 4]))
        with torch.no_grad():
            sc.eval()
            sc.eval_mode = dict(steps=4)
            ev = sc.token_losses(self.x, native_path(arm('tr_m4b1_sc'))).mean()
        self.assertAlmostEqual(float(loss), float(ev), places=4)  # training forward == evaluation forward

    def test_short_depth_has_no_taps(self):
        sc = small('tr_m4b1_sc')
        calls = []
        core = [sc.blocks[1], sc.blocks[2], *sc.core_extra]
        hooks = [b.register_full_backward_hook(lambda mod, gi, go, j=j: calls.append(j)) for j, b in enumerate(core)]
        sc.train()
        sc.train_steps = (1, 1)
        sc.token_losses(self.x, native_path(arm('tr_m4b1_sc'))).mean().backward()
        sc.train_steps = None
        for h in hooks:
            h.remove()
        self.assertEqual(sorted(calls), list(range(6)))


if __name__ == '__main__':
    unittest.main()
