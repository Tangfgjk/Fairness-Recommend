import itertools
import unittest
import numpy as np

from e0_rule_fidelity import compare_rankings, joint_states, regions, state_distribution, tie_aware_overlap


class RuleFidelityTests(unittest.TestCase):
    def test_joint_rule_uses_product_and_mean_not_mean_mastery(self):
        m, f, d = joint_states([[.8, .5]], [[.9, .7]], [[1, 1], [1, 0]])
        np.testing.assert_allclose(m, [[.4, .8]])
        np.testing.assert_allclose(f, [[.8, .9]])
        np.testing.assert_allclose(d, [[.4, .1]])

    def test_tied_boundary_cannot_compensate_for_missing_strict_winner(self):
        self.assertEqual(tie_aware_overlap([[0.,1.,1.]], [[1,2]], 2)[0], .5)
        self.assertEqual(tie_aware_overlap([[0.,1.,1.]], [[0,2]], 2)[0], 1.)

    def test_tie_aware_overlap_matches_enumeration(self):
        d = np.array([0., .1, .1, .1, .5])
        for n in (1,2,3):
            sets = list(itertools.combinations(range(5), n))
            optimum = min(d[list(s)].sum() for s in sets)
            optimal_sets = [set(s) for s in sets if abs(d[list(s)].sum()-optimum)<1e-12]
            for s in sets:
                expected = max(len(set(s)&t)/n for t in optimal_sets)
                self.assertAlmostEqual(tie_aware_overlap([d], [s], n)[0], expected)

    def test_positive_pool_membership_and_ordering_are_separate(self):
        d = np.array([[0.,1.,2.,3.,4.,5.]])
        r = compare_rankings(d, [[2,0,5,1,3,4]], [7], 3, pool_size=4)[0]
        self.assertAlmostEqual(r['overlap_share'], 2/3)
        self.assertAlmostEqual(r['in_rule_top50_share'], 2/3)
        self.assertAlmostEqual(r['outside_rule_top50_share'], 1/3)
        self.assertAlmostEqual(r['distance_gap'], 4/3)

    def test_full_positive_pool_can_be_learned_with_wrong_top_order(self):
        r = compare_rankings([[0.,1.,2.,3.,4.,5.]], [[3,2,1,0,4,5]], [0], 2, 4)[0]
        self.assertEqual(r['in_rule_top50_share'], 1.)
        self.assertEqual(r['overlap_share'], 0.)
        self.assertEqual(r['distance_gap'], 2.)

    def test_identical_model_has_zero_gap_and_full_recall(self):
        rows = compare_rankings([[.1,.2,.3,.4]], [[0,1,2,3]], [3], 2, 4)
        self.assertEqual(rows[0]['distance_gap'], 0.)
        self.assertEqual(rows[0]['tie_aware_overlap_share'], 1.)

    def test_region_boundaries_and_squared_components_reconcile(self):
        m, f = np.array([.75,.85,.2]), np.array([.85,.75,.8])
        r = regions(m,f)
        self.assertEqual(sum(v['slots'] for v in r), 3)
        self.assertEqual(next(v['slots'] for v in r if v['mastery_region']=='near' and v['forgetting_region']=='near'), 2)
        s = state_distribution(m,f,np.hypot(.8-m,.8-f))
        self.assertAlmostEqual(s['both_within_0.05'], 2/3)

    def test_invalid_rankings_are_rejected(self):
        with self.assertRaises(ValueError):
            compare_rankings([[0.,1.,2.]], [[0,0,2]], [0], 1, 3)


if __name__ == '__main__':
    unittest.main()
