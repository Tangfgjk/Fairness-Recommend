import unittest
import numpy as np
from kc_popularity_audit import projection
from mastery_distribution import distribution


class RepeatedHistoryTests(unittest.TestCase):
    def test_count_weighted_aggregation_matches_original_rows_and_differs_from_deduplication(self):
        q=np.array([[1,1,0],[0,0,1]])
        mastery=np.array([.2,.4,.9]);records=np.array([0,0,0,1])
        counts=np.bincount(records,minlength=2)
        direct_values=[];direct_weights=[]
        for e in records:
            ks=np.flatnonzero(q[e]);direct_values.extend(mastery[ks]);direct_weights.extend([1/len(ks)]*len(ks))
        direct=distribution(direct_values,direct_weights)
        aggregated=distribution(mastery,counts@projection(q))
        np.testing.assert_allclose(direct[1],aggregated[1])
        self.assertEqual(aggregated[0]['total_weight'],4)
        self.assertAlmostEqual(aggregated[0]['below_0p8_share'],.75)
        deduplicated=distribution(mastery,(counts>0)@projection(q))
        self.assertAlmostEqual(deduplicated[0]['below_0p8_share'],.5)


if __name__=='__main__':unittest.main()
