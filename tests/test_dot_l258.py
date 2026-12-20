"""L258 / L258b: Huginn-depth arms and the deep recipe with a quarter-batch one-loop loss."""
import unittest

import torch

from efficient_llm.warm_order.loop_screen import SPECS, STEPS, native_path
from tests.test_dot_l243 import arm, small

P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'


class TestL258(unittest.TestCase):
    x = torch.randint(0, 1000, (4, 96))

    def test_specs(self):
        a, b = SPECS[P + 'tr_m4b2_ex1q_eqw2'], SPECS[P + 'tr_m4b2_eqw2']
        self.assertEqual({k for k in set(a['dotrec']) | set(b['dotrec']) if a['dotrec'].get(k) != b['dotrec'].get(k)},
                         {'depth_aux_r1', 'depth_aux_rows'})
        self.assertEqual(STEPS[P + 'tr_m4b2_ex1q_eqw2'], 64128)
        d = SPECS[P + 'tr_r32b8_eqw2']['dotrec']
        self.assertEqual((d['mean_recurrence'], d['backprop'], d['depth_p1']), (32, 8, None))
        h = SPECS['huginn_p2c4c2_r32b8_lr28_eqs']['full']
        self.assertEqual((h['mean_recurrence'], h['backprop']), (32, 8))

    def test_quarter_rows_loss(self):
        m, base = small('tr_m4b2_ex1q'), small('tr_m4b2')
        m.train(); base.train()
        # find a step whose sampled depth is > 1 (the aux applies) and one at depth 1 (it does not)
        deep = next(s for s in range(200) if sum(m.sample_steps(s)) > 1)
        one = next((s for s in range(2000) if sum(m.sample_steps(s)) == 1), None)
        torch.manual_seed(1); l1 = m.train_loss(self.x, native_path(arm('tr_m4b2_ex1q')), deep, 1000)
        torch.manual_seed(1); l0 = base.train_loss(self.x, native_path(arm('tr_m4b2')), deep, 1000)
        m.train_steps = (0, 1)  # with gradients on: under no_grad the model takes its evaluation depth instead
        r1 = m.token_losses(self.x[:1], native_path(arm('tr_m4b2_ex1q'))).mean()
        m.train_steps = None
        self.assertAlmostEqual(float(l1), float(.5 * l0 + .5 * r1), places=4)  # one of 4 rows -> x[:1]
        if one is not None:
            torch.manual_seed(1); a = m.train_loss(self.x, native_path(arm('tr_m4b2_ex1q')), one, 1000)
            torch.manual_seed(1); b = base.train_loss(self.x, native_path(arm('tr_m4b2')), one, 1000)
            self.assertAlmostEqual(float(a), float(b), places=5)  # depth 1: no extra loss


if __name__ == '__main__':
    unittest.main()
