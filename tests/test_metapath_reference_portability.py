"""Cross-platform reference loading must retain the frozen checkpoint checks."""
import copy
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
import tempfile
import unittest
from unittest.mock import patch

import torch

from debias.io import ROOT, digest, sha256
from maed.io import source_hash as inherited_hash
import maed_v2.training as frozen_training
import scripts.run_graph_causal_debias as reference


@dataclass
class ReferenceState:
    dataset: str
    provenance: dict


def source_hash_for_style(windows):
    files = sorted((ROOT / 'maed_v2').glob('*.py'))
    files += [ROOT / 'scripts/run_maed_v2_training.py']
    entries = {}
    for path in files:
        relative = path.relative_to(ROOT).as_posix()
        entries[str(PureWindowsPath(relative)) if windows else relative] = sha256(path)
    return digest({'inherited': inherited_hash(), 'v2': entries})


class ReferencePortabilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'reference.pt'
        old_files = {'C:\\original\\Data_Fin_New\\toy\\Q.txt': 'unchanged-data'}
        current_files = {'/data/project/Data_Fin_New/toy/Q.txt': 'unchanged-data'}
        self.state = ReferenceState('toy', {'files': current_files, 'state_hash': digest(current_files)})
        self.windows_hash = source_hash_for_style(True)
        self.posix_hash = source_hash_for_style(False)
        self.config = {'seed': 2024}
        assets = {'state_hash': digest(old_files), 'graph_audit': {'state_sources': old_files}, 'chunk_size': 23}
        contract = {'version': frozen_training.VERSION, 'method': 'C0', 'config': self.config,
                    'source_hash': self.windows_hash, 'assets_hash': digest(assets), 'chunk_size': 23, 'seed': 2024}
        self.checkpoint = {'training_version': frozen_training.VERSION, 'method': 'C0',
                           'source_hash': self.windows_hash, 'config': self.config, 'assets': assets,
                           'contract': contract, 'contract_hash': digest(contract)}
        # Exercise the actual frozen reader with the source digest produced on Linux.
        for target in (reference, frozen_training):
            active = patch.object(target, 'source_hash', return_value=self.posix_hash)
            active.start()
            self.addCleanup(active.stop)

    def load(self, checkpoint=None):
        torch.save(self.checkpoint if checkpoint is None else checkpoint, self.path)
        return reference.read_reference(self.state, self.path)

    def test_windows_reference_loads_on_posix_without_mutating_reader_or_archive(self):
        torch.save(self.checkpoint, self.path)
        before = sha256(self.path)
        loaded = reference.read_reference(self.state, self.path)
        self.assertEqual(loaded['contract_hash'], self.checkpoint['contract_hash'])
        self.assertEqual(frozen_training.source_hash(), self.posix_hash)
        self.assertEqual(sha256(self.path), before)

    def test_native_posix_reference_still_loads(self):
        checkpoint = copy.deepcopy(self.checkpoint)
        checkpoint['source_hash'] = self.posix_hash
        checkpoint['contract']['source_hash'] = self.posix_hash
        checkpoint['contract_hash'] = digest(checkpoint['contract'])
        self.assertEqual(self.load(checkpoint)['source_hash'], self.posix_hash)

    def test_unknown_source_is_rejected_even_with_consistent_contract(self):
        checkpoint = copy.deepcopy(self.checkpoint)
        checkpoint['source_hash'] = 'f' * 64
        checkpoint['contract']['source_hash'] = 'f' * 64
        checkpoint['contract_hash'] = digest(checkpoint['contract'])
        with self.assertRaisesRegex(ValueError, 'source hash'):
            self.load(checkpoint)

    def test_changed_frozen_source_bytes_are_rejected(self):
        original = reference.sha256
        def different(path):
            return 'f' * 64 if Path(path).name == 'compgcn_layer.py' else original(path)
        with patch.object(reference, 'sha256', side_effect=different):
            with self.assertRaisesRegex(ValueError, 'source hash'):
                self.load()

    def test_corrupted_contract_is_rejected(self):
        checkpoint = copy.deepcopy(self.checkpoint)
        checkpoint['contract_hash'] = 'invalid'
        with self.assertRaisesRegex(ValueError, 'contract hash'):
            self.load(checkpoint)

    def test_contract_source_mismatch_is_rejected(self):
        checkpoint = copy.deepcopy(self.checkpoint)
        checkpoint['contract']['source_hash'] = 'invalid'
        checkpoint['contract_hash'] = digest(checkpoint['contract'])
        with self.assertRaisesRegex(ValueError, 'source hash'):
            self.load(checkpoint)

    def test_changed_payload_is_rejected(self):
        checkpoint = copy.deepcopy(self.checkpoint)
        checkpoint['assets']['extra'] = 'modified'
        with self.assertRaisesRegex(ValueError, 'payload'):
            self.load(checkpoint)

    def test_changed_dataset_is_rejected(self):
        self.state.provenance['files']['/data/project/Data_Fin_New/toy/Q.txt'] = 'modified'
        with self.assertRaisesRegex(ValueError, 'education state files'):
            self.load()


if __name__ == '__main__':
    unittest.main()
