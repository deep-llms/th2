"""L259: one forward with rows [:8] at depth 1 and rows [8:] at depth R (shared final pass) equals two separate forwards."""
import unittest

import torch

from efficient_llm.warm_order.loop_screen import SPECS, native_path
from tests.test_dot_l243 import arm, small

P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'


def flat_grads(m):
    return {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}


class TestL259(unittest.TestCase):
    x = torch.randint(0, 1000, (8, 96))

    def test_spec(self):
        a, b = SPECS[P + 'tr_m4b2_pk_eqw2']['dotrec'], SPECS[P + 'tr_m4b2_eqw2']['dotrec']
        self.assertEqual({k for k in set(a) | set(b) if a.get(k) != b.get(k)}, {'pack_r1'})

    def test_packed_forward_and_gradient_equal_two_separate_forwards(self):
        m, ref = small('tr_m4b2_pk'), small('tr_m4b2')
        path = native_path(arm('tr_m4b2_pk'))
        m.train(); ref.train()
        for nk in ((3, 2), (0, 2), (6, 2)):
            n_a = 2  # 0.25 of 8 rows
            m.zero_grad(set_to_none=True); ref.zero_grad(set_to_none=True)
            m.train_steps, m._pack_rows = nk, n_a
            tl = m.token_losses(self.x, path)
            m._pack_rows = None
            loss = .5 * tl[:n_a].mean() + .5 * tl[n_a:].mean()
            loss.backward()
            ref.train_steps = (0, 1)
            la = ref.token_losses(self.x[:n_a], path)
            ref.train_steps = nk
            lb = ref.token_losses(self.x[n_a:], path)
            (.5 * la.mean() + .5 * lb.mean()).backward()
            m.train_steps = ref.train_steps = None
            self.assertTrue(torch.allclose(tl[:n_a], la, atol=1e-5), nk)
            self.assertTrue(torch.allclose(tl[n_a:], lb, atol=1e-5), nk)
            gm, gr = flat_grads(m), flat_grads(ref)
            self.assertEqual(set(gm), set(gr))
            for k in gm:
                self.assertTrue(torch.allclose(gm[k], gr[k], atol=1e-6, rtol=1e-4), (nk, k))

    def test_train_loss_uses_the_split_only_when_deep(self):
        m, ref = small('tr_m4b2_pk'), small('tr_m4b2')
        m.train(); ref.train()
        one = next((s for s in range(3000) if sum(m.sample_steps(s)) == 1), None)
        if one is not None:
            a = m.train_loss(self.x, native_path(arm('tr_m4b2_pk')), one, 1000)
            b = ref.train_loss(self.x, native_path(arm('tr_m4b2')), one, 1000)
            self.assertAlmostEqual(float(a), float(b), places=5)
        deep = next(s for s in range(200) if sum(m.sample_steps(s)) > 2)
        a = m.train_loss(self.x, native_path(arm('tr_m4b2_pk')), deep, 1000)
        self.assertTrue(torch.isfinite(a))


if __name__ == '__main__':
    unittest.main()
