import unittest
import numpy as np
from scipy.spatial.distance import jensenshannon
from knowledge_calibration import reference_jsd,macro_summary
from kc_popularity_audit import projection,list_exposure


class CalibrationTests(unittest.TestCase):
    def test_full_knowledge_same_support_and_divergence_not_distance(self):
        p=np.array([[6,3,1],[0,0,2]],float);q=np.array([[1,1,8],[1,0,0]],float)
        value,valid=reference_jsd(p,q)
        np.testing.assert_allclose(value,[jensenshannon(a,b,base=2)**2 for a,b in zip(p,q)],atol=1e-14)
        self.assertTrue(valid.all());self.assertAlmostEqual(value[1],1)

    def test_missing_wrong_history_not_turned_into_perfect_match(self):
        value,valid=reference_jsd([[0,0],[0,2]],[[1,0],[0,3]])
        self.assertTrue(np.isnan(value[0]));self.assertFalse(valid[0])
        self.assertEqual(macro_summary(value,valid),{'mean':0.,'eligible_students':1,'excluded_students':1})

    def test_average_individual_divergences_not_divergence_of_average(self):
        p=np.eye(2);q=p[::-1]
        self.assertEqual(reference_jsd(p,q)[0].mean(),1)
        self.assertEqual(reference_jsd(p.mean(0)[None],q.mean(0)[None])[0][0],0)

    def test_rule_reference_zero_is_tautological_and_n_changes_target(self):
        weights=projection([[1,0],[0,1],[1,1]])
        rule=np.array([[0,2]])
        a=list_exposure(rule[:,:1],weights);b=list_exposure(rule,weights)
        self.assertEqual(reference_jsd(a,a)[0][0],0)
        self.assertGreater(reference_jsd(a,b)[0][0],0)

    def test_counts_are_normalized_and_all_dimensions_checked(self):
        self.assertEqual(reference_jsd([[2,1]],[[4,2]])[0][0],0)
        with self.assertRaises(ValueError):reference_jsd([[1,0]],[[1,0,0]])
        with self.assertRaises(ValueError):reference_jsd([[1,0]],[[0,0]])
        with self.assertRaises(ValueError):reference_jsd([[1,-1]],[[1,1]])


if __name__=='__main__':unittest.main()
