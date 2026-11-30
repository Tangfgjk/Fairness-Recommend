from pathlib import Path
import tempfile
import unittest
import numpy as np
from debias.io import write_json, sha256, digest
from metapath_replay_validation import archive_regression, stabilize_prior, replay_contract, POLICY, LEGACY_RUNNER, V2_POLICY, V2_RUNNER, V2_VALIDATION, V3_POLICY, V3_RUNNER, V3_VALIDATION, V4_POLICY, V4_RUNNER, V4_VALIDATION


class NumericReplayTests(unittest.TestCase):
    def test_small_cross_gpu_difference_below_top50_is_accepted(self):
        # 17 near-zero catalog scores fail the old allclose, while ranks stay exact.
        old = np.linspace(5., -20., 1084, dtype=np.float32)
        actual = old.copy()
        slots = np.flatnonzero(np.abs(old) < .2)[:17]
        actual[slots] += .00022
        np.testing.assert_array_equal(np.argsort(-actual)[:50], np.argsort(-old)[:50])
        self.assertFalse(np.allclose(actual, old, rtol=1e-4, atol=1e-4))
        result = archive_regression(actual, old)
        self.assertEqual(result['mode'], 'archive_diagnostic_only')

    def test_small_unchanged_ranking_is_not_rejected_by_redundant_rms_limit(self):
        old = np.linspace(5., -20., 1084, dtype=np.float32)
        actual = old + np.float32(.0002055)
        actual[-1] += np.float32(.00038)
        result = archive_regression(actual, old)
        self.assertGreater(result['rms_difference'], .0002)
        self.assertLess(result['max_absolute_difference'], .001)
        self.assertTrue(result['archive_top50_identical'])

    def test_archive_score_error_is_recorded_without_a_threshold(self):
        old = np.linspace(5., -20., 100, dtype=np.float32)
        result = archive_regression(old + .01, old)
        self.assertGreater(result['max_absolute_difference'], .009)
        self.assertEqual(result['mode'], 'archive_diagnostic_only')

    def test_cross_machine_rank_changes_are_audited_without_interrupting(self):
        old = np.linspace(5., -20., 100, dtype=np.float32)
        old[48:50] = [0., -.00002]
        actual = old.copy()
        actual[49] += .00022
        result = archive_regression(actual, old)
        self.assertFalse(result['archive_top50_identical'])
        self.assertEqual(result['mode'], 'archive_diagnostic_only')

    def test_changed_top5_membership_is_explicit_in_audit(self):
        old = np.array([.4, .3, .2, .1, 0., -.00002, -1., -2., -3., -4.], dtype=np.float32)
        actual = old.copy(); actual[5] += .00022
        result = archive_regression(actual, old)
        self.assertIn(5, result['changed_set_Ns'])
        self.assertAlmostEqual(result['archive_top_n']['5']['set_overlap'], .8)

    def test_nonfinite_is_rejected(self):
        with self.assertRaises((ValueError, AssertionError)):
            archive_regression(np.array([np.nan]), np.array([np.nan]))

    def test_resume_uses_saved_prior_exactly_despite_tiny_reduction_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            prior = [.64557534249255, .3508349714860499, .001829807372237027, .0017598786491629043]
            write_json(output / 'run_config.json', {'prior': prior})
            fresh = np.array(prior) + np.array([-3e-9, 3e-9, 0, 0])
            np.testing.assert_array_equal(stabilize_prior(output, fresh), prior)
            np.testing.assert_array_equal(stabilize_prior(output, np.array(prior) + .001), prior)
            write_json(output / 'run_config.json', {'prior': [-1, 0, 0, 1]})
            with self.assertRaisesRegex(ValueError, 'Invalid saved'):
                stabilize_prior(output, fresh)

    def legacy_and_new(self):
        old = {'version': 'frozen-mp2-weight-replay-v1', 'runner_sha256': LEGACY_RUNNER,
               'prior': [.5, .3, .1, .1], 'checkpoint_sha256': 'checkpoint', 'intervention_sha256': 'same-fusion'}
        new = {**old, 'version': 'frozen-mp2-weight-replay-v5', 'runner_sha256': 'new-runner',
               'archive_regression_policy': POLICY, 'validation_sha256': 'validation'}
        return old, new

    def complete_fixture(self, output, contract, active_name='run_config.json'):
        names = {'audit.json', 'all_metrics.csv', 'all_deltas.csv'}
        names |= {p + '/' + f for p in ('original', 'mean', 'equal') for f in ('logits.npy', 'metrics.json', 'path_weights.npz')}
        for name in names:
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'fixture')
        outputs = {p.relative_to(output).as_posix(): sha256(p) for p in output.rglob('*') if p.is_file()}
        write_json(output / 'complete.json', {'contract_hash': digest(contract), 'contract_file': active_name, 'outputs': outputs})

    def test_old_completed_run_is_verified_without_rewriting_or_replaying(self):
        old, new = self.legacy_and_new()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_json(output / 'run_config.json', old)
            self.complete_fixture(output, old)
            hashes = {p: sha256(p) for p in output.rglob('*') if p.is_file()}
            self.assertTrue(replay_contract(output, new)['complete'])
            self.assertFalse((output / 'run_config_numeric_v2.json').exists())
            for path, checksum in hashes.items():
                self.assertEqual(sha256(path), checksum)

    def test_partial_continuation_is_explicit_and_preserves_original_contract(self):
        old, new = self.legacy_and_new()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_json(output / 'run_config.json', old)
            original = sha256(output / 'run_config.json')
            active = replay_contract(output, new)
            self.assertFalse(active['complete'])
            self.assertEqual(active['contract_file'], 'run_config_numeric_v5.json')
            self.assertIn(digest(old), active['accepted_query_hashes'])
            self.assertTrue((output / 'numeric_v5_transition.json').exists())
            self.assertEqual(sha256(output / 'run_config.json'), original)
            self.complete_fixture(output, new, active['contract_file'])
            self.assertTrue(replay_contract(output, new)['complete'])
            changed = {**new, 'checkpoint_sha256': 'different'}
            with self.assertRaisesRegex(ValueError, 'contract changed'):
                replay_contract(output, changed)

    def test_corrupt_completed_result_is_never_reused(self):
        old, new = self.legacy_and_new()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_json(output / 'run_config.json', old)
            self.complete_fixture(output, old)
            (output / 'original/metrics.json').write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'output changed'):
                replay_contract(output, new)

    def test_v2_partial_queries_remain_accepted_without_rewriting_old_contracts(self):
        old, new = self.legacy_and_new()
        v2 = {**new, 'version': 'frozen-mp2-weight-replay-v2', 'runner_sha256': V2_RUNNER,
              'archive_regression_policy': V2_POLICY, 'validation_sha256': V2_VALIDATION}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_json(output / 'run_config.json', old)
            write_json(output / 'run_config_numeric_v2.json', v2)
            before = sha256(output / 'run_config_numeric_v2.json')
            active = replay_contract(output, new)
            self.assertIn(digest(v2), active['accepted_query_hashes'])
            self.assertIn(digest(old), active['accepted_query_hashes'])
            self.assertEqual(sha256(output / 'run_config_numeric_v2.json'), before)
            v2['intervention_sha256'] = 'changed-inference'
            write_json(output / 'run_config_numeric_v2.json', v2)
            with self.assertRaisesRegex(ValueError, 'continuation contract changed'):
                replay_contract(output, new)

    def test_v3_cached_queries_are_preserved_for_diagnostic_only_continuation(self):
        old, new = self.legacy_and_new()
        v3 = {**new, 'version': 'frozen-mp2-weight-replay-v3', 'runner_sha256': V3_RUNNER,
              'archive_regression_policy': V3_POLICY, 'validation_sha256': V3_VALIDATION}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_json(output / 'run_config.json', old)
            write_json(output / 'run_config_numeric_v3.json', v3)
            before = sha256(output / 'run_config_numeric_v3.json')
            active = replay_contract(output, new)
            self.assertIn(digest(v3), active['accepted_query_hashes'])
            self.assertEqual(sha256(output / 'run_config_numeric_v3.json'), before)

    def test_v4_completed_and_empty_runs_survive_runtime_check_removal(self):
        old, new = self.legacy_and_new()
        v4 = {**new, 'version': 'frozen-mp2-weight-replay-v4', 'runner_sha256': V4_RUNNER,
              'archive_regression_policy': V4_POLICY, 'validation_sha256': V4_VALIDATION}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_json(output / 'run_config.json', v4)
            active = replay_contract(output, new)
            self.assertIn(digest(v4), active['accepted_query_hashes'])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_json(output / 'run_config.json', v4)
            self.complete_fixture(output, v4)
            hashes = {p: sha256(p) for p in output.rglob('*') if p.is_file()}
            self.assertTrue(replay_contract(output, new)['complete'])
            self.assertEqual(hashes, {p: sha256(p) for p in hashes})


if __name__ == '__main__':
    unittest.main()
