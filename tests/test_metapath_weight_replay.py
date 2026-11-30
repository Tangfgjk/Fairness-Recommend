import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from metapath_fixture import setup
from metapath_graph.experiment import state_hash
from metapath_weight_replay import fixed_weights, capture_gate, replace_query_fusion, query_variants, training_mean
from scripts.run_metapath_weight_replay import save_query, read_query, source_proof, paper_report, KEYS, POLICIES, runtime_query_variants

torch.set_num_threads(2)


class FrozenWeightReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model, self.factory, self.ctx, self.state, self.bundle = setup(self.tmp.name, 'MP2')
        # Exercise an actually nonuniform trained-like gate, not zero init only.
        with torch.no_grad():
            self.model.layer.gate.output.weight.fill_(.3)
            self.model.layer.gate.path_bias[0].fill_(1.)
        self.model.eval()

    def test_unavailable_paths_mask_and_zero_mass_equal_fallback(self):
        valid = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
        actual = fixed_weights([.8, 0, .2, 0], valid, torch.float64)
        torch.testing.assert_close(actual, torch.tensor([[.8, 0, .2, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.float64))
        with self.assertRaises(ValueError):
            fixed_weights([0, 0, 0, 0], valid, torch.float32)
        with self.assertRaises(ValueError):
            fixed_weights([1, float('nan'), 0, 0], valid, torch.float32)

    def test_fast_replay_matches_full_graph_override_and_freezes_all_state(self):
        before = state_hash(self.model)
        with torch.no_grad():
            initial = self.model.semantic_initials()
        scores, weights, valid, proof = query_variants(self.model, self.bundle, self.factory, 2, initial,
                                                       [.7, .2, .05, .05], reference_check=True)
        self.assertTrue(all(r['full_encode_equivalent'] for r in proof.values()))
        self.assertFalse(np.allclose(weights['original'], weights['equal']))
        self.assertFalse(np.allclose(scores['original'], scores['mean']))
        self.assertEqual(before, state_hash(self.model))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.assertEqual(len(self.model.layer.gate._forward_hooks), 0)

    def test_train_mean_does_not_build_test_query_or_use_test_weights(self):
        with torch.no_grad():
            initial = self.model.semantic_initials()
            with patch.object(self.factory, 'build_query', side_effect=AssertionError('test state used')):
                prior, audit = training_mean(self.model, self.bundle, self.factory, self.state.train, initial)
        self.assertAlmostEqual(float(prior.sum()), 1.)
        self.assertEqual(audit['students'], len(self.state.train))

    def test_hook_restored_on_exception(self):
        with self.assertRaises(RuntimeError):
            with capture_gate(self.model.layer.gate, 0):
                raise RuntimeError('interruption')
        self.assertFalse(self.model.layer.gate._forward_hooks)

    def test_empty_query_falls_back_and_other_entities_are_unchanged(self):
        from dataclasses import dataclass
        @dataclass
        class Encoded:
            entities: torch.Tensor
        encoded = Encoded(torch.randn(5, 20))
        snap = SimpleNamespace(calls=1, h0=torch.randn(20), paths=torch.randn(4, 20), valid=torch.zeros(4, dtype=torch.bool))
        result = replace_query_fusion(encoded, 2, snap, torch.zeros(4))
        torch.testing.assert_close(result.entities[2], snap.h0)
        torch.testing.assert_close(result.entities[[0, 1, 3, 4]], encoded.entities[[0, 1, 3, 4]], rtol=0, atol=0)

    def test_query_resume_hashes_reject_partial_contract_and_corruption(self):
        from pathlib import Path
        folder = Path(self.tmp.name)
        scores = {p: np.arange(8, dtype=float) for p in ('original', 'mean', 'equal')}
        weights = {p: np.full(4, .25) for p in scores}
        self.assertIsNone(read_query(folder, 2, 'contract'))
        save_query(folder, 2, 'contract', scores, weights, np.ones(4, dtype=bool), {'check': True})
        self.assertTrue(read_query(folder, 2, 'contract')[1]['check'])
        with self.assertRaises(ValueError):
            read_query(folder, 2, 'different')
        (folder / 'uid2.npz').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            read_query(folder, 2, 'contract')

    def test_source_model_drift_is_rejected(self):
        old = {'frozen': 'same', 'extension': {'encoder.py': 'a'}}
        with patch('scripts.run_metapath_weight_replay.implementation_sources', return_value={'frozen': 'same', 'extension': {'encoder.py': 'b'}}), \
             patch('scripts.run_metapath_weight_replay.reference_source_hashes', return_value={'native': 'same'}):
            with self.assertRaisesRegex(ValueError, 'source drift'):
                source_proof(old)

    def test_real_runtime_does_not_trigger_float_equivalence_assertions(self):
        def device_sensitive(*args, reference_check=False):
            if reference_check:
                raise AssertionError('1 / 591800 entity elements differ by 1.19e-6')
            return 'scores-ready'
        with patch('scripts.run_metapath_weight_replay.query_variants', side_effect=device_sensitive) as call:
            self.assertEqual(runtime_query_variants(None, None, None, 13, None, None), 'scores-ready')
            self.assertFalse(call.call_args.kwargs['reference_check'])

    def test_report_uses_new_replay_labels_and_original_sources_remain_separate(self):
        from pathlib import Path
        from debias.io import write_json
        root = Path(self.tmp.name)
        folder = root / 'runs/replay/train/Eedi'
        for policy in POLICIES:
            top = {}
            for n in range(5, 51, 5):
                row = {k: .5 for k in KEYS}
                for ref in ('MP0', 'E0'):
                    row.update({f'Ada_delta_vs_{ref}': 0., f'KG4Ex-NOV-Set_delta_vs_{ref}': 0.,
                                f'quality_pass_vs_{ref}': True})
                top[str(n)] = row
            write_json(folder / policy / 'metrics.json', {'top_n': top})
        write_json(folder / 'complete.json', {'fixture': True})
        args = SimpleNamespace(run_id='replay', mean_source='train')
        with patch('scripts.run_metapath_weight_replay.ROOT', root):
            paper_report('Eedi', args)
        text = (root / 'runs/论文格式文档统计/replay/train/Eedi_one_metric_per_table.html').read_text(encoding='utf-8')
        self.assertEqual(text.count('<table>'), 10)
        self.assertIn('固定平均权重', text)
        self.assertIn('逐 N 教育质量参考预算', text)
        self.assertIn('不等于独立训练的 MP1', text)


if __name__ == '__main__':
    unittest.main()
