from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import torch

from metapath_fixture import setup
from metapath_graph.graph import compile_hops, PATHS, path_support, structural_hash, validate_graph


class MetaPathGraphTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.model, self.factory, self.ctx, self.state, self.bundle = setup(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_six_families_dedup_zero_state_and_query_isolation(self):
        f = self.factory
        train = f.build_training()
        self.assertEqual(set(train.family.tolist()), {0, 1, 2, 3, 5, 6})
        self.assertEqual(len(f.train_history), 4)
        ids = self.bundle.entity2id
        for uid in (2, 3):
            self.assertEqual(int(train.degree[ids[f"uid{uid}"]]), 0)
        query = f.build_query(2)
        self.assertEqual(int(query.degree[ids["uid3"]]), 0)
        self.assertGreater(int(query.degree[ids["uid2"]]), 0)
        self.assertNotIn(self.bundle.relation2id["exfr0.00"], query.relation.tolist())
        self.assertIn(self.bundle.relation2id["mlkc0.00"], query.relation.tolist())
        before = structural_hash(query)
        f.history[3].clear()
        f.protocol._queries[3] = []
        self.assertEqual(before, structural_hash(f.build_query(2)))
        with self.assertRaises(ValueError):
            f.build_query(0)

    def test_all_arms_share_identical_actual_graph(self):
        hashes = []
        for arm in ("MP0", "MP1", "MP2"):
            _, f, *_ = setup(self.tmp.name, arm)
            hashes.append((structural_hash(f.build_training()), structural_hash(f.build_query(2))))
        self.assertEqual(len(set(hashes)), 1)

    def test_path_receiver_kinds_and_support(self):
        g = self.factory.build_query(2)
        hops = compile_hops(g, torch.float64)
        for name, kind in (("student", 0), ("exercise", 1)):
            for selectors in PATHS[name]:
                mass, counts = path_support(hops, selectors)
                self.assertTrue(torch.equal(mass > 0, counts > 0))
                self.assertTrue((self.factory.entity_kinds[counts > 0] == kind).all())
        self.assertEqual(int(path_support(hops, PATHS["student"][2])[1][self.bundle.entity2id["uid2"]]), 2)

    def test_invalid_direction_and_degree_rejected(self):
        g = self.factory.build_training()
        direction = g.direction.clone()
        direction[0] = 1
        with self.assertRaisesRegex(ValueError, "direction"):
            validate_graph(replace(g, direction=direction), self.factory.entity_kinds)
        with self.assertRaisesRegex(ValueError, "degree"):
            validate_graph(replace(g, degree=g.degree + 1), self.factory.entity_kinds)
        relation = g.relation.clone()
        relation[0] = self.bundle.relation2id['rec']
        with self.assertRaisesRegex(ValueError, 'Relation ID'):
            validate_graph(replace(g, relation=relation), self.factory.entity_kinds,
                           self.factory.relation_families,self.factory.relation_directions)
