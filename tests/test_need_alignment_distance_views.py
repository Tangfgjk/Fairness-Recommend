import unittest
import numpy as np
from need_alignment_distance_views import density_grid,state_summary


class DistanceViewsTests(unittest.TestCase):
    def test_average_distance_is_not_distance_of_average_coordinate(self):
        p=[[0,1,.6,.8,.2],[1,2,1.,.8,.2]]
        result=state_summary(p,0.)
        self.assertAlmostEqual(result['mastery_mean'],.8)
        self.assertAlmostEqual(result['mean_distance'],.2)
        self.assertAlmostEqual(result['distance_regret'],.2)

    def test_histogram_preserves_endpoints_and_repeated_recommendations(self):
        points=density_grid([0,1,.8,.8],[0,1,.8,.8],40)
        self.assertEqual(sum(p[2] for p in points),4)
        self.assertIn([0,0,1],points)
        self.assertIn([39,39,1],points)
        self.assertIn([32,32,2],points)

    def test_coordinates_must_reproduce_original_formula(self):
        with self.assertRaises(ValueError):
            state_summary([[0,1,.8,.8,.1]],0.)
        with self.assertRaises(ValueError):
            density_grid([1.1],[.8])


if __name__=='__main__':unittest.main()
