"""L255: equal-training-time depth-mixture arms (one-pass share p and deep depth D)."""
import unittest

from efficient_llm.warm_order.loop_screen import SPECS, STEPS

P = 'dotpair_c4_p2c2_r1_inj_lin_si_coda_we_tbp_mha128_muon_lr14e4_p1q50_p1c6c1_parsched_'
GRID = {'p30d5': (.3, 5, 54400), 'p40d5': (.4, 5, 56832), 'p50d5': (.5, 5, 59520), 'p60d5': (.6, 5, 62464),
        'p70d5': (.7, 5, 65792), 'p50d3': (.5, 3, 67584), 'p50d9': (.5, 9, 48000)}


class L255Tests(unittest.TestCase):
    def test_grid(self):
        base = SPECS[P + 'eqw2']
        for tag, (p, d, steps) in GRID.items():
            s = SPECS[f'{P}sch_{tag}_eqt']
            mix = s['dotrec']['depth_mix']
            self.assertEqual(mix, ((p, 1), (round(1 - p, 2), d)))
            self.assertAlmostEqual(sum(q for q, _ in mix), 1.0)
            self.assertEqual(STEPS[f'{P}sch_{tag}_eqt'], steps)
            self.assertEqual(steps % 128, 0)
            self.assertIsNone(s['dotrec']['depth_p1'])
            self.assertEqual(s['dotrec']['backprop'], 1)
            self.assertFalse(s['dotrec'].get('full_backprop'))
            # identical to eqw2 apart from the step count and the depth sampler
            self.assertEqual({k for k in set(s) | set(base) if k != 'dotrec' and s.get(k) != base.get(k)}, {'steps'})
            changed = {k for k in set(s['dotrec']) | set(base['dotrec']) if s['dotrec'].get(k) != base['dotrec'].get(k)}
            self.assertLessEqual(changed, {'depth_mix', 'depth_p1', 'log_pgrad', 'mean_recurrence'})

    def test_equal_time(self):
        # the L254 fit t = 3767 + 702 * mean depth gives every arm eqw2's 4,793 s within 1%
        for tag, (p, d, steps) in GRID.items():
            t = steps / 72960 * (3767 + 702 * (p + (1 - p) * d))
            self.assertLess(abs(t / 4793 - 1), .01, tag)


if __name__ == '__main__':
    unittest.main()
