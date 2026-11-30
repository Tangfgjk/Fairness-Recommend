"""Mechanism checks for optimality, tie handling and exposure accounting."""
import unittest

import numpy as np

from e0_demand_audit import (allocation_audit, boundary_support, enumerate_group_bounds,
                             exposure, group_bounds, quality_rows)
from debias.metrics import total_variation


class DemandAuditTests(unittest.TestCase):
    def test_different_equal_optima_are_not_penalized(self):
        a = np.array([[.9, .9, .9, .7]])
        row = quality_rows(a, 1-a, np.array([[1, 2]]), [12], 2)[0]
        self.assertEqual(row['Ada_regret'], 0.)
        self.assertEqual(row['Ada_eligible_slot_share_eps0.00'], 1.)
        self.assertEqual(row['Ada_exact_set_overlap'], .5)

    def test_regret_uses_original_multi_concept_product(self):
        mastery = np.array([.8, .5])
        a = 1 - np.abs(.8-np.array([mastery[0], mastery[1], mastery.prod()]))
        row = quality_rows(a[None], (1-a)[None], np.array([[1, 2]]), [4], 2)[0]
        self.assertAlmostEqual(row['Ada_upper'], .85)
        self.assertAlmostEqual(row['E0_Ada'], .65)
        self.assertAlmostEqual(row['Ada_regret'], .2)

    def test_exact_group_bounds_match_exhaustive_optima(self):
        for cost in ([0., 1., 1., 2.], [1., 1., 1., 1.], [.1, .2, .3, .4]):
            for n in (1, 2, 3):
                mask = np.array([True, False, True, False])
                low, high = group_bounds([cost], n, mask)
                expected = enumerate_group_bounds(cost, n, mask)
                np.testing.assert_allclose([low[0], high[0]], expected)

    def test_near_boundary_preserves_clear_winners(self):
        cost = np.array([[0., .99, 1., 1.01, 3.]])
        mask = np.array([False, True, False, True, False])
        low, high = group_bounds(cost, 2, mask, .02)
        self.assertEqual(low[0], 0.)
        self.assertEqual(high[0], .5)
        support, _ = boundary_support(cost, 2, .02)
        np.testing.assert_array_equal(support, [[True, True, True, True, False]])

    def test_same_aggregate_exposure_can_be_wrong_for_both_students(self):
        ref = np.array([[0], [1]])
        chosen = np.array([[1], [0]])
        self.assertEqual(total_variation(exposure(ref, 3), exposure(chosen, 3)), 0.)
        result = allocation_audit(chosen, [[0., 1., 2.], [1., 0., 2.]], 1)
        self.assertEqual(result['eligible_slots'], 0)
        self.assertEqual(result['other_student_only_slots'], 2)
        self.assertEqual(result['no_student_demand_slots'], 0)

    def test_out_of_cohort_need_is_separate_from_misallocation(self):
        result = allocation_audit(np.array([[1], [2]]), [[0., 1., 2.], [1., 0., 2.]], 1)
        self.assertEqual(result['other_student_only_slots'], 1)
        self.assertEqual(result['no_student_demand_slots'], 1)

    def test_invalid_lists_or_tolerances_are_rejected(self):
        for chosen in ([[0, 0]], [[-1, 1]], [[0, 3]]):
            with self.assertRaises(ValueError):
                exposure(np.array(chosen), 3)
        with self.assertRaises(ValueError):
            boundary_support([[0., 1.]], 1, -.01)


if __name__ == '__main__':
    unittest.main()
