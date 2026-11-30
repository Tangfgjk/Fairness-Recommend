import unittest
import numpy as np
from scipy.spatial.distance import jensenshannon

from paper_popularity import (hmt_partition,category_profiles,student_groups,
                              recommendation_profiles,js_divergence,cumulative_curve)


class PaperPopularityTests(unittest.TestCase):
    def test_head_is_twenty_percent_mass_not_twenty_percent_items(self):
        pop=np.array([20]+[1]*80)
        p=hmt_partition(pop)
        self.assertEqual(p['cuts'][0],1)
        self.assertAlmostEqual(p['history_mass'][0],.2)
        self.assertEqual(p['cuts'][1],81)  # The equal-frequency block is never split.
        self.assertFalse(p['three_nonempty_groups'])

    def test_positive_boundary_ties_whole_and_zero_history_tail(self):
        p=hmt_partition(np.array([5,5,4,3,2,1,0]))
        np.testing.assert_array_equal(p['category'],[0,0,1,1,2,2,2])
        self.assertEqual(p['cuts'],[2,4])
        np.testing.assert_allclose(p['history_mass'],[.5,.35,.15])

    def test_single_popularity_tie_is_not_forced_into_three_categories(self):
        p=hmt_partition(np.array([2,2,2,2]))
        np.testing.assert_array_equal(p['category'],[0,0,0,0])
        self.assertFalse(p['three_nonempty_groups'])

    def test_common_order_distinguishes_cold_concentration(self):
        order=np.array([0,1,2])
        curve=cumulative_curve([0,0,100],order)
        np.testing.assert_array_equal(curve,[0,0,0,1])
        self.assertEqual(cumulative_curve([100,0,0],order)[1],1.)

    def test_user_macro_average_differs_from_pooled_history(self):
        h=np.array([[99,1,0],[0,1,0]])
        p=category_profiles(h,[0,1,2])
        self.assertAlmostEqual(p[:,0].mean(),.495)
        self.assertNotAlmostEqual(p[:,0].mean(),h[:,0].sum()/h.sum())

    def test_groups_use_history_with_deterministic_uid_ties(self):
        p=np.array([[.8,.2,0],[.8,.2,0],[.4,.6,0],[.4,.6,0],[.1,.9,0],[.1,.9,0],[.1,.9,0]])
        g,t=student_groups(p,np.arange(7)[::-1])
        np.testing.assert_array_equal(np.bincount(g),[3,2,2])
        self.assertTrue(t[0]['equal_at_boundary'])
        self.assertTrue(t[1]['equal_at_boundary'])

    def test_js_handles_zeros_and_is_the_square_of_scipy_distance(self):
        p=np.array([[1,0,0],[.2,.3,.5],[0,1,0]])
        q=np.array([[0,0,1],[.4,.4,.2],[0,1,0]])
        v=js_divergence(p,q)
        np.testing.assert_allclose(v,[jensenshannon(a,b,base=2)**2 for a,b in zip(p,q)],atol=1e-15)
        np.testing.assert_allclose(v,js_divergence(q,p))
        self.assertEqual(v[0],1.)
        self.assertEqual(v[2],0.)

    def test_group_mean_js_cannot_be_replaced_by_js_of_group_means(self):
        p=np.array([[1,0,0],[0,1,0]])
        q=p[::-1]
        self.assertEqual(js_divergence(p,q).mean(),1.)
        self.assertEqual(js_divergence(p.mean(0)[None],q.mean(0)[None])[0],0.)

    def test_recommendation_category_and_curve_boundary_reconcile(self):
        p=hmt_partition(np.array([10,7,5,3,1,0]))
        a=np.array([[0,3],[2,5]])
        q=recommendation_profiles(a,p['category'])
        curve=cumulative_curve(np.bincount(a.ravel(),minlength=6),p['order'])
        self.assertAlmostEqual(curve[p['cuts'][0]],q[:,0].mean())
        self.assertAlmostEqual(curve[p['cuts'][1]],q[:,:2].sum(1).mean())

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):hmt_partition(np.array([0,0]))
        with self.assertRaises(ValueError):category_profiles([[0,0]],[0,1])
        with self.assertRaises(ValueError):recommendation_profiles([[0,0]],[0,1])
        with self.assertRaises(ValueError):js_divergence([[.5,0]],[[1.,0]])


if __name__=='__main__':unittest.main()
