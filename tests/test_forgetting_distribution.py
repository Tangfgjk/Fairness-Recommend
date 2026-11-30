import unittest
import numpy as np
from mastery_distribution import distribution
from kc_popularity_audit import projection


class ForgettingDistributionTests(unittest.TestCase):
    def test_exercise_mean_and_fractional_kc_mean_agree_but_bins_differ(self):
        f=np.array([.2,.8]);q=np.array([[1,1]])
        ex=distribution(f@projection(q).T)[0]
        kc=distribution(f,projection(q)[0])[0]
        self.assertEqual(ex['mean'],kc['mean'])
        self.assertEqual(ex['at_least_0p8_share'],0)
        self.assertEqual(kc['at_least_0p8_share'],.5)

    def test_zero_and_repeated_attempts_are_retained(self):
        s,p,c=distribution([0,.9],[3,1])
        self.assertEqual(s['total_weight'],4)
        self.assertEqual(p[0],.75)
        self.assertAlmostEqual(s['mean'],.225)


if __name__=='__main__':unittest.main()
