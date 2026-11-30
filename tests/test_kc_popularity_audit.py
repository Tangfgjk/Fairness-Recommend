import unittest
import numpy as np
import csv
import tempfile
from pathlib import Path
from kc_popularity_audit import projection,mass_partition,list_exposure,probabilities,row_tv,set_overlap


class KnowledgeAuditTests(unittest.TestCase):
    def test_fractional_projection_preserves_each_exercise_mass(self):
        q=np.array([[1,1,0],[0,1,0],[1,1,1]])
        w=projection(q)
        np.testing.assert_allclose(w.sum(1),1)
        result=list_exposure(np.array([[0,1],[1,2]]),w)
        np.testing.assert_allclose(result.sum(1),2)
        np.testing.assert_allclose(result.sum(0),np.bincount([0,1,1,2],minlength=3)@w)

    def test_full_associations_are_a_distinct_non_mass_preserving_sensitivity(self):
        q=np.array([[1,1],[1,0]])
        self.assertEqual(list_exposure(np.array([[0,1]]),projection(q,False)).sum(),3)
        self.assertEqual(list_exposure(np.array([[0,1]]),projection(q)).sum(),2)

    def test_whole_ties_and_empty_categories(self):
        p=mass_partition([5.,5.,4.,3.,2.,1.,0.])
        np.testing.assert_array_equal(p['category'],[0,0,1,1,2,2,2])
        np.testing.assert_array_equal(p['cuts'],[2,4])
        self.assertEqual(mass_partition([2.,2.,2.])['counts'][0],3)

    def test_fractional_ties_use_stable_concept_id(self):
        p=mass_partition([1/3,1/3+1e-13,1/3,0.])
        np.testing.assert_array_equal(p['order'],[0,1,2,3])
        self.assertEqual(p['counts'][0],3)

    def test_coverage_overlap_does_not_imply_allocation_agreement(self):
        a=np.array([[9.,1.]]); b=np.array([[1.,9.]])
        recovery,jaccard=set_overlap(a,b)
        self.assertEqual(recovery[0],1)
        self.assertEqual(jaccard[0],1)
        self.assertAlmostEqual(row_tv(a,b)[0],.8)

    def test_macro_and_pooled_full_association_shares_differ(self):
        counts=np.array([[9.,1.],[0.,1.]])
        self.assertAlmostEqual(probabilities(counts).mean(0)[0],.45)
        self.assertNotAlmostEqual(probabilities(counts).mean(0)[0],counts.sum(0)[0]/counts.sum())

    def test_missing_q_and_empty_profiles_rejected(self):
        with self.assertRaises(ValueError):projection([[0,0]])
        with self.assertRaises(ValueError):probabilities([[0,0]])
        with self.assertRaises(ValueError):list_exposure(np.array([[0,0]]),np.ones((1,2)))

    def test_step_concepts_not_silently_replaced_with_problem_union(self):
        from scripts.analyze_e0_kc_popularity import event_history
        with tempfile.TemporaryDirectory() as temp:
            raw=Path(temp)
            (raw/'student_split.csv').write_text('entity_id,split\nuid0,train\nuid1,test\n')
            (raw/'interactions_all.csv').write_text('entity_id,question,concepts\nuid0,0,0\nuid1,0,\n')
            history,audit=event_history(raw,np.array([[1,1]]),np.array([0,1]))
            np.testing.assert_allclose(history,[[1,0],[.5,.5]])
            self.assertEqual(audit['empty_event_concepts_Q_fallback_rows'],1)
            self.assertEqual(audit['nonempty_event_concepts_different_from_Q_rows'],1)


if __name__=='__main__':unittest.main()
