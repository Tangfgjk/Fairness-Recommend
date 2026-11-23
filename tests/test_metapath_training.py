from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import csv
import sys

import numpy as np
import torch

from debias.io import digest, model_modules, read_json, write_json
from graph_causal import RecSampler
from metapath_fixture import setup
from metapath_graph.experiment import EpochIndices, fit, state_hash, lock_json, export_scores, verify_complete, REQUIRED_OUTPUTS, RECEIPT_VERSION
from metapath_graph.diagnostics import full_test_support_summary
from scripts.report_metapath import highlighted
import scripts.report_metapath as report_module


def training_fixture(folder, arm="MP2"):
    model, factory, ctx, state, bundle = setup(folder, arm)
    state.q = ctx.q
    state.distance = np.full((4, 8), .2)
    original = model_modules()
    triples = original.read_triples(state.graph / "triples.txt", bundle.entity2id, bundle.relation2id)
    item_ids = [bundle.entity2id[f"ex{i}"] for i in range(8)]
    data = original.TripleDataset(triples, {v:k for k,v in bundle.relation2id.items()}, item_ids,
                                  original.build_positive_tails_by_hr(triples), 1, 2024)
    sampler = RecSampler(data, bundle.relation2id["rec"], state, bundle.entity2id, np.arange(8)/8, 0., 2024)
    return model, factory, ctx, state, bundle, data, sampler


class MetaPathTrainingTests(unittest.TestCase):
    def test_shared_initialization_sampling_and_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            hashes, schedules = [], []
            for arm in ("MP0", "MP1", "MP2"):
                model, _, _, _, _, _, sampler = training_fixture(folder, arm)
                hashes.append(state_hash(model, False))
                schedules.append(EpochIndices(sampler, 1).checksum)
            self.assertEqual(len(set(hashes)), 1)
            self.assertEqual(len(set(schedules)), 1)
            target = Path(folder)/"contract.json"
            value = {"numeric_keys": {0:"mastery", 6:"wrong"}, "paths": ((2,0),(0,0))}
            lock_json(target, value)
            lock_json(target, value)
            with self.assertRaises(ValueError):lock_json(target,{"different":True})

    def test_full_triples_gradient_and_aligned_catalog_bypass(self):
        with tempfile.TemporaryDirectory() as folder:
            model, factory, ctx, state, bundle, data, _ = training_fixture(folder)
            graph = factory.build_training()
            model.train()
            encoded=model.encode_graph(graph)
            triples=[data.triples[i] for i in (0,4,9)]
            x=torch.tensor(triples)
            loss=torch.nn.functional.binary_cross_entropy(torch.sigmoid(model.score_logits(*x.T,encoded)),torch.ones(3))
            loss.backward()
            self.assertGreater(float(model.layer.gate.output.weight.grad.abs().sum()),0.)
            self.assertGreater(float(model.layer.common.w_forward.grad.abs().sum()),0.)
            model.eval()
            query=factory.build_query(2)
            encoded=model.encode_graph(query)
            items=torch.tensor([bundle.entity2id[f'ex{i}'] for i in range(8)])
            uid=bundle.entity2id['uid2'];rec=bundle.relation2id['rec']
            all_scores=model.score_rec_all(torch.tensor([uid]),items,encoded,rec)[0]
            aligned=model.score_logits(torch.full_like(items,uid),torch.full_like(items,rec),items,encoded)
            torch.testing.assert_close(all_scores,aligned,atol=1e-5,rtol=1e-5)
            initial=model.semantic_initials()
            a=model.encode_graph(query,initial=initial).entities.detach()
            model.encode_graph(factory.build_query(3))
            b=model.encode_graph(factory.build_query(2),initial=initial).entities.detach()
            torch.testing.assert_close(a,b,atol=0,rtol=0)
            with self.assertRaisesRegex(ValueError,'Cross-query'):
                model.score_rec_all(torch.tensor([bundle.entity2id['uid3']]),items,encoded,rec)
            bypass=model.encode_graph(graph,mode='bypass')
            torch.testing.assert_close(model.score_logits(*x.T,bypass),model.base.score_logits(*x.T),atol=0,rtol=0)

    def test_positive_gate_multi_batch_mid_epoch_replay(self):
        cfg={'bs':6,'learning_rate':.001,'epochs':2}
        contract={'dataset':'toy','arm':'MP2','test':'positive_gate_replay'}
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            one,f,_,_,_,data,sampler=training_fixture(a)
            opt1=fit(one,f.build_training(),data,sampler,cfg,Path(a)/'out',contract,torch.device('cpu'),progress=False)
            two,f,_,_,_,data,sampler=training_fixture(b)
            def interrupt(epoch,batch):
                if epoch==1 and batch==1:raise RuntimeError('mid-epoch failure')
            with self.assertRaisesRegex(RuntimeError,'mid-epoch'):
                fit(two,f.build_training(),data,sampler,cfg,Path(b)/'out',contract,torch.device('cpu'),after_batch=interrupt,progress=False)
            saved=torch.load(Path(b)/'out/last.pt',map_location='cpu',weights_only=False)
            self.assertEqual(saved['epoch'],1)
            restored,f,_,_,_,data,sampler=training_fixture(b)
            opt2=fit(restored,f.build_training(),data,sampler,cfg,Path(b)/'out',contract,torch.device('cpu'),progress=False)
            for name,value in one.state_dict().items():
                torch.testing.assert_close(value,restored.state_dict()[name],atol=0,rtol=0,msg=name)
            self.assertGreater(float(one.layer.gate.output.weight.detach().abs().sum()),0.)
            for i,state1 in opt1.state_dict()['state'].items():
                for name,value in state1.items():
                    other=opt2.state_dict()['state'][i][name]
                    if torch.is_tensor(value):torch.testing.assert_close(value,other,atol=0,rtol=0)
                    else:self.assertEqual(value,other)
            for epoch in (1,2):
                r1=read_json(Path(a)/f'out/epochs/{epoch:03d}.json')
                r2=read_json(Path(b)/f'out/epochs/{epoch:03d}.json')
                self.assertEqual(r1['sampling_sha256'],r2['sampling_sha256'])
                self.assertEqual(r1['loss'],r2['loss'])
            with self.assertRaisesRegex(ValueError,'contract'):
                fit(restored,f.build_training(),data,sampler,cfg,Path(b)/'out',{'other':1},torch.device('cpu'),progress=False)

    def test_report_ties_and_metric_direction(self):
        self.assertEqual(highlighted([.5,.50000001,.4],True),['<b>0.5000</b>','<b>0.5000</b>','<u>0.4000</u>'])
        self.assertEqual(highlighted([.5,.4,.3],False),['0.5000','<u>0.4000</u>','<b>0.3000</b>'])
        baseline={'Ada':.7,'KG4Ex-NOV-Set':.97}
        row={'Ada':.689,'KG4Ex-NOV-Set':.94,'Ada_delta_vs_E0':-.02,'KG4Ex-NOV-Set_delta_vs_E0':-.005}
        q=report_module.quality_comparison(row,baseline)
        self.assertFalse(q['quality_pass_vs_MP0'])
        self.assertFalse(q['quality_pass_vs_E0'])
        row.update(Ada=.69,Ada_delta_vs_E0=-.01)
        q=report_module.quality_comparison(row,baseline)
        self.assertTrue(q['quality_pass_vs_MP0'])
        self.assertTrue(q['quality_pass_vs_E0'])

    def test_paper_report_from_verified_receipts_without_training(self):
        from debias.io import DATASETS, sha256
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for ds in DATASETS:
                for arm in ('MP0','MP1','MP2'):
                    target=root/'runs/synthetic_report'/ds/arm/'seed2024'
                    config={'dataset':ds,'arm':arm,'sources':'synthetic fixture, not experiment results','config':{'epochs':1}}
                    metrics={'top_n':{str(n):{**{k:.7 for k,*_ in report_module.METRICS},
                        'Ada_delta_vs_E0':-.002,'KG4Ex-NOV-Set_delta_vs_E0':-.01} for n in range(5,51,5)}}
                    write_json(target/'run_config.json',config)
                    write_json(target/'metrics.json',metrics)
                    write_json(target/'initialization.json',{'graph_sha256':'same_graph','shared_state_sha256':'same_init'})
                    for name in REQUIRED_OUTPUTS-{'run_config.json','metrics.json','initialization.json'}:
                        (target/name).write_bytes(b'synthetic mandatory output, not a trained model')
                    write_json(target/'epochs/001.json',{'epoch':1,'fixture':True})
                    write_json(target/'complete.json',{'receipt_version':RECEIPT_VERSION,'final_epoch':1,'contract_hash':digest(config),'outputs':{
                        p.relative_to(target).as_posix():sha256(p) for p in target.rglob('*') if p.is_file()}})
            with patch.object(report_module,'ROOT',root),patch.object(sys,'argv',['report','--run-id','synthetic_report']):
                report_module.main()
            out=root/'runs/论文格式文档统计/synthetic_report'
            text=(out/'Eedi_one_metric_per_table.html').read_text(encoding='utf-8')
            self.assertIn('相对MP0和历史E0',text)
            self.assertIn('越低越接近需求参照',text)
            self.assertEqual(text.count('<section>'),10)
            with (out/'all_metrics.csv').open(encoding='utf-8-sig',newline='') as f:
                rows=list(csv.DictReader(f))
                self.assertEqual(len(rows),90)
                self.assertEqual(rows[0]['quality_pass_vs_E0'],'True')
                self.assertIn('Ada_delta_vs_MP0',rows[0])
            with (out/'quality_budget.csv').open(encoding='utf-8-sig',newline='') as f:
                self.assertEqual(len(list(csv.DictReader(f))),90)

    def test_empty_or_partial_completion_receipt_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)
            config={'config':{'epochs':1},'scope':'invalid receipt test'}
            write_json(target/'run_config.json',config)
            write_json(target/'complete.json',{'receipt_version':RECEIPT_VERSION,'final_epoch':1,'contract_hash':digest(config),'outputs':{}})
            with self.assertRaisesRegex(ValueError,'missing required'):
                verify_complete(target,config)

    def test_export_full_test_path_support_matches_masks(self):
        with tempfile.TemporaryDirectory() as folder:
            model,factory,ctx,state,bundle,*_=training_fixture(folder)
            exported=export_scores(model,bundle,factory,state,torch.device('cpu'),progress=False)
            support=exported.support
            self.assertEqual(support['student_instance_counts'].shape,(len(state.test),4))
            self.assertEqual(support['exercise_instance_counts'].shape,(len(state.test),8,4))
            np.testing.assert_array_equal(support['student_instance_counts']>0,exported.valid)
            summary=full_test_support_summary(support)
            self.assertEqual(summary['users'],len(state.test))
            self.assertEqual(sum(summary['student_valid_path_count_histogram']),len(state.test))
            self.assertEqual(sum(summary['candidate_valid_path_count_histogram']),len(state.test)*8)
            # Last test student has no wrong-history edge; the full-cohort audit
            # must retain this difference rather than extrapolate the first query.
            self.assertEqual(support['student_instance_counts'][1,3],0)
