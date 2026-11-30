import unittest
import numpy as np
from need_alignment import evaluate_ranking, score_ranking, tie_audit


class NeedAlignmentTests(unittest.TestCase):
    def test_population_agreement_does_not_imply_personal_agreement(self):
        q = np.eye(2, dtype=int)
        rule = np.array([[0, 1], [1, 0]])
        rank = np.array([[1, 0], [0, 1]])
        distance = np.array([[0., 1.], [1., 0.]])
        s, _, _ = evaluate_ranking(rank, rule, q, distance, np.ones((2, 2)),
                                   {0: {0}, 1: {1}}, np.array([0, 1]), 1)
        self.assertAlmostEqual(s['JSD_need'], 1.)
        self.assertAlmostEqual(s['KC_JSD_population'], 0.)
        self.assertAlmostEqual(s['KC_TV_population'], 0.)
        self.assertAlmostEqual(s['distance_regret'], 1.)

    def test_multiple_concepts_preserve_one_unit_per_item(self):
        q = np.array([[1, 1, 0], [0, 0, 1]])
        rank = np.array([[0, 1]])
        s, _, p = evaluate_ranking(rank, rank, q, np.array([[0., 1.]]),
                                   np.array([[.9, .2]]), {7: {0}}, [7], 1)
        np.testing.assert_array_equal(p, [[.5, .5, 0.]])
        self.assertEqual(s['JSD_need'], 0.)
        self.assertAlmostEqual(s['KG4Ex-NOV-Set'], .5)

    def test_archive_formats_and_stable_ties(self):
        a = [{'uid': 'uid2', 'scores': [1., 1., 0.]},
             {'uid': 'uid1', 'scores': [0., 1., 2.]}]
        b = [['uid2', [1., 1., 0.]], ['uid1', [0., 1., 2.]]]
        x, r = score_ranking(a, [1, 2], 3)
        y, t = score_ranking(b, [1, 2], 3)
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(r, t)
        np.testing.assert_array_equal(r[1], [0, 1, 2])
        self.assertEqual(tie_audit(x, 1)['boundary_tied_student_share'], .5)

    def test_duplicate_uid_and_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            score_ranking([['uid1', [0]], ['uid1', [1]]], [1], 1)
        with self.assertRaises(ValueError):
            score_ranking([['uid1', [float('nan')]]], [1], 1)

    def test_empty_wrong_reference_is_excluded_not_zero(self):
        q = np.eye(2, dtype=int); rank = np.array([[0, 1], [0, 1]])
        s, users, _ = evaluate_ranking(rank, rank, q, np.tile([0., 1.], (2, 1)),
                                       np.ones((2, 2)), {0: set(), 1: set()}, [0, 1], 1,
                                       wrong=np.array([[0., 0.], [0., 1.]]))
        self.assertEqual(s['wrong_eligible_students'], 1)
        self.assertEqual(s['JSD_wrong'], 1.)
        self.assertIsNone(users[0]['JSD_wrong'])


if __name__ == '__main__':
    unittest.main()
