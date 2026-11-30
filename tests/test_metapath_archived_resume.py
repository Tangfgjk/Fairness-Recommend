"""Archived-helper execution must fix source drift without weakening contracts."""
import copy
import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from debias.io import digest,write_json,sha256
from metapath_graph.experiment import verify_complete,REQUIRED_OUTPUTS,RECEIPT_VERSION
from scripts.resume_metapath import archived_dependencies,source_changes,HELPER,file_hash


class ArchivedResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.helper=self.root/HELPER
        self.helper.parent.mkdir(parents=True)
        self.old=b"def read_reference(*a): return 'archived'\ndef verify_reference_graph(*a): return 'verified'\ndef report(*a): return 'reported'\n"
        self.helper.write_bytes(self.old+b'# New portability helper; keep these disk bytes intact.\n')
        model=self.root/'metapath_graph/model.py';model.parent.mkdir();model.write_text('MODEL = 1\n')
        self.exp=SimpleNamespace(read_reference=lambda:'current',verify_reference_graph=lambda:None,
                                 report=lambda:None,sha256=file_hash)
        self.exp.implementation_sources=lambda:{'frozen':'unchanged-frozen-model',
            'extension':{name:self.exp.sha256(self.root/name) for name in (HELPER,'metapath_graph/model.py')}}
        self.archived=copy.deepcopy(self.exp.implementation_sources())
        self.archived['extension'][HELPER]=hashlib.sha256(self.old).hexdigest()

    def context(self,content=None):
        resolver=patch('scripts.resume_metapath.verified_git_source',return_value=(self.old if content is None else content,'a'*40))
        resolver.start();self.addCleanup(resolver.stop)
        return archived_dependencies(self.exp,self.archived,self.root)

    def test_exact_archived_code_executes_and_disk_and_globals_are_preserved(self):
        before=self.helper.read_bytes()
        previous={name:getattr(self.exp,name) for name in ('sha256','read_reference','report','verify_reference_graph')}
        with self.context() as proof:
            self.assertEqual(self.exp.read_reference(),'archived')
            self.assertEqual(self.exp.implementation_sources(),self.archived)
            self.assertEqual(proof['executed_sha256'],self.archived['extension'][HELPER])
            self.assertEqual(self.helper.read_bytes(),before)
        self.assertEqual(self.helper.read_bytes(),before)
        for name,value in previous.items():self.assertIs(getattr(self.exp,name),value)

    def test_original_contract_guard_goes_red_then_green_with_executed_source(self):
        folder=self.root/'run';folder.mkdir()
        saved={'config':{'epochs':1},'sources':self.archived}
        proposed={**saved,'sources':self.exp.implementation_sources()}
        write_json(folder/'run_config.json',saved)
        for name in REQUIRED_OUTPUTS-{'run_config.json'}:(folder/name).write_bytes(b'synthetic test output')
        write_json(folder/'epochs/001.json',{'epoch':1})
        write_json(folder/'complete.json',{'receipt_version':RECEIPT_VERSION,'final_epoch':1,
            'contract_hash':digest(saved),'outputs':{p.relative_to(folder).as_posix():sha256(p) for p in folder.rglob('*') if p.is_file()}})
        with self.assertRaisesRegex(ValueError,'different contract'):verify_complete(folder,proposed)
        with self.context():
            proposed['sources']=self.exp.implementation_sources()
            self.assertTrue(verify_complete(folder,proposed))

    def test_model_dependency_changes_are_not_whitelisted(self):
        (self.root/'metapath_graph/model.py').write_text('MODEL = 2\n')
        with self.assertRaisesRegex(ValueError,'Training/scoring'):
            with self.context():pass

    def test_frozen_model_and_dependency_set_changes_are_rejected(self):
        current=self.exp.implementation_sources()
        with self.assertRaisesRegex(ValueError,'Frozen model'):
            source_changes(self.archived,{**current,'frozen':'modified'})
        current['extension']['additional.py']='0'*64
        with self.assertRaisesRegex(ValueError,'dependency set'):
            source_changes(self.archived,current)

    def test_unverified_git_bytes_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'byte verification'):
            with self.context(b'not the archived source'):pass

    def test_exception_restores_globals(self):
        original=self.exp.sha256
        with self.assertRaisesRegex(RuntimeError,'probe'):
            with self.context():raise RuntimeError('probe')
        self.assertIs(self.exp.sha256,original)

    def test_native_exact_sources_need_no_git_lookup(self):
        archived=self.exp.implementation_sources()
        with patch('scripts.resume_metapath.verified_git_source',side_effect=AssertionError('unneeded')):
            with archived_dependencies(self.exp,archived,self.root) as proof:
                self.assertEqual(proof['mode'],'native-exact')

    def test_working_helper_changes_during_execution_are_rejected(self):
        with self.context():
            self.helper.write_bytes(b'another concurrent change')
            with self.assertRaisesRegex(ValueError,'changed during'):
                self.exp.implementation_sources()
