import unittest
import numpy as np
from mastery_distribution import distribution,EDGES


class MasteryDistributionTests(unittest.TestCase):
    def test_decimal_boundaries_go_to_right_bin_and_one_is_retained(self):
        s,p,c=distribution(EDGES)
        np.testing.assert_array_equal(c,[1]*9+[2])
        self.assertAlmostEqual(s['below_0p8_share'],8/11)
        self.assertAlmostEqual(s['equal_0p8_share'],1/11)
        self.assertAlmostEqual(s['at_least_0p8_share'],3/11)

    def test_fractional_kc_weights_preserve_exercise_mass(self):
        s,p,c=distribution([.2,.8,.9],[.5,.5,1])
        self.assertEqual(s['total_weight'],2)
        self.assertAlmostEqual(s['mean'],.7)
        self.assertAlmostEqual(s['below_0p8_share'],.25)
        self.assertEqual(p.sum(),1)

    def test_product_is_different_from_individual_kc_mastery(self):
        kc=distribution([.8,.8],[.5,.5])[0]
        exercise=distribution([.8*.8])[0]
        self.assertEqual(kc['at_least_0p8_share'],1)
        self.assertEqual(exercise['at_least_0p8_share'],0)

    def test_target_band_includes_both_decimal_endpoints(self):
        self.assertEqual(distribution([.75,.85])[0]['within_0p75_0p85_share'],1)
        self.assertEqual(distribution([.7,.9])[0]['within_0p70_0p90_share'],1)

    def test_bad_values_do_not_get_silently_clipped_or_dropped(self):
        for values,weights in [([1.1],None),([np.nan],None),([.5],[0]),([.2,.5],[1])]:
            with self.assertRaises(ValueError):distribution(values,weights)


if __name__=='__main__':unittest.main()
