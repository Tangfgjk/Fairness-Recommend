"""Synthetic-only diagnostic checks. No real datasets, checkpoints or model calls."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory as SystemTemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from debias.io import ROOT, read_json, write_json, sha256
from exploratory_bias.core import (Settings, counts, head_mask, gini, tv, probability,
    stable_alternative, paired_exposure_ci, partial_rank_corr, tertiles)
from exploratory_bias.evidence import Evidence, load_evidence
from exploratory_bias.experiments import exp5
from scripts.run_exploratory_bias_diagnostics import run_stage, completed, immutable_json, overview


def TemporaryDirectory():
    # Keep temporary fixtures inside this workspace, including in restricted Windows shells.
    parent=Path(__file__).resolve().parents[1]/'tmp/exploratory_bias_tests'
    parent.mkdir(parents=True,exist_ok=True)
    return SystemTemporaryDirectory(dir=parent)


def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def synthetic_evidence():
    users,items,kcs=10,54,3
    q=np.eye(kcs,dtype=int)[np.arange(items)%kcs]
    mastery=np.full((users,kcs),.7)
    distance=np.tile(np.arange(items)*.0001,(users,1))
    distance[8]=np.roll(distance[8],2)
    c=SimpleNamespace(name='synthetic',q=q,mastery=mastery,distance=distance,
        forget=np.full((users,items),.6),train=np.arange(6),test=np.arange(6,10),
        frequency=np.r_[np.full(27,10),np.full(27,2)],
        difficulty=np.full(items,.5),discrimination=np.full(items,.7))
    rng=np.random.default_rng(71)
    names=('E0','M4','C0-A','C0-B','C4-B')
    scores={name:rng.normal(size=(4,items)) for name in names}
    # Different pair counts deliberately distinguish macro vs pair-weighted CFP.
    pairs=np.array([[6,0,30],[7,0,30],[7,1,31],[7,2,32]],dtype=int)
    scores['E0'][0,0]=2;scores['E0'][0,30]=1
    for h,l in pairs[1:,1:]:scores['E0'][1,h]=-2;scores['E0'][1,l]=1
    def metrics(a):
        rank=np.argsort(-a,axis=1,kind='stable')
        return {'per_user':[{'uid':int(u),'N':n,'Ada':.70+float(a[i,0])*.0001,
                    'KG4Ex-NOV-Set':.90,'Ep_t0.5':.2} for i,u in enumerate(c.test) for n in range(5,51,5)],
                'ranked_top50':[{'uid':int(u),'exercises':r[:50].tolist()} for u,r in zip(c.test,rank)],
                'top_n':{str(n):{'Ada':.7,'KG4Ex-NOV-Set':.9,'RuleOverlap':.1} for n in range(5,51,5)}}
    interventions={'B_full':scores['C0-B'].copy(),'B_no_neighbors':scores['C0-B']+.02*rng.normal(size=(4,items)),
                   'semantic_current_C0':rng.normal(size=(4,items))}
    return Evidence(c,pairs,scores,{k:metrics(a) for k,a in scores.items()},interventions,
        {k:metrics(a) for k,a in interventions.items()},np.arange(1,items+1),np.arange(2,items+2),
        np.arange(users)*5+1,np.linspace(.1,.9,users),np.arange(items)%10,
        {'queries':[{'uid':int(u),'degree':3,'self_norm':1.} for u in c.test],
         'representation':{},'parameters_updated':False},
        provenance={'matching':{'distance_gap':.02,'mastery_gap':.05,'forgetting_gap':.05,
                               'min_log_frequency_gap':float(np.log(2))}})


class StatisticalContractTests(unittest.TestCase):
    def test_head_ties_and_zeros(self):
        np.testing.assert_array_equal(head_mask([7,5,5,0,0],.4),[True,True,True,False,False])
        np.testing.assert_array_equal(head_mask([7,0,0,0,0],.8),[True,False,False,False,False])

    def test_known_concentration_and_rejection(self):
        self.assertAlmostEqual(gini([1,1,1,1]),0)
        self.assertAlmostEqual(gini([0,0,0,4]),.75)
        self.assertAlmostEqual(tv([1,0],[0,1]),1)
        for a in ([0,0],[-1,2],[np.nan,1]):
            with self.assertRaises(ValueError):probability(a)

    def test_paired_student_bootstrap_identical_is_zero(self):
        a=np.array([[0,1],[1,2],[2,3]])
        ci=paired_exposure_ci(a,a,a[::-1],4,np.array([True,False,False,False]),25,41)
        for value in ci.values():self.assertEqual(value,{'CI95_low':0.,'CI95_high':0.})

    def test_boundary_only_changes_allowed_band(self):
        rng=np.random.default_rng(73);d=np.arange(20,dtype=float)
        np.testing.assert_array_equal(stable_alternative(d,5,0,rng),np.arange(5))
        for _ in range(20):
            a=stable_alternative(d,5,2,rng)
            self.assertEqual(len(set(a)),5)
            self.assertTrue({0,1}<=set(a))
            self.assertTrue(set(a)<=set(range(7)))
            self.assertGreaterEqual(d[a].mean(),d[:5].mean())
        tied=np.array([0,1,1,1,2.])
        choices={tuple(stable_alternative(tied,2,0,rng)) for _ in range(20)}
        self.assertGreater(len(choices),1)

    def test_constant_correlations_and_training_ties(self):
        self.assertIsNone(partial_rank_corr(np.ones(10),np.arange(10),np.arange(10)))
        labels,cut=tertiles([1,1,1,1],[0,1,2])
        self.assertEqual(cut,[1.,1.]);self.assertEqual(labels.tolist(),['low','low','high'])

    def test_cfp_macro_average_not_pair_weighted(self):
        e=synthetic_evidence();s=Settings(bootstrap_repeats=5,alternative_repeats=2)
        with TemporaryDirectory() as folder:
            out=Path(folder);exp5(e,s,out)
            row=next(r for r in csv_rows(out/'conditional_frequency_summary.csv')
                     if r['model']=='E0' and r['subset']=='original_fixed_pairs')
            self.assertAlmostEqual(float(row['CFP']),.5)  # (1+0)/2, not 1/4
            self.assertEqual(int(row['eligible_students']),2)

    def test_empty_strict_subset_is_NA(self):
        e=synthetic_evidence();e.ctx.difficulty[27:]=1
        with TemporaryDirectory() as folder:
            out=Path(folder);exp5(e,Settings(bootstrap_repeats=3),out)
            rows=csv_rows(out/'conditional_frequency_summary.csv')
            strict=[r for r in rows if r['subset']=='attribute_matched_subset']
            self.assertTrue(strict)
            self.assertTrue(all(r['CFP']=='' and r['eligible_students']=='0' for r in strict))

    def test_pair_conditions_reject_changed_frequency(self):
        e=synthetic_evidence();e.ctx.frequency[30:33]=9
        with TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError,'frequency gap'):
                exp5(e,Settings(),Path(folder))


class ArtifactWorkflowTests(unittest.TestCase):
    def test_six_stages_synthetic_end_to_end_and_verified_resume(self):
        e=synthetic_evidence();before={k:a.copy() for k,a in e.scores.items()}
        settings=Settings(bootstrap_repeats=4,alternative_repeats=2)
        with TemporaryDirectory() as folder:
            root=Path(folder)
            for stage in range(1,7):
                out=root/f'stage{stage}'
                run_stage(e,settings,out,stage,'synthetic-code')
                self.assertTrue(completed(out))
                self.assertTrue((out/'index.html').is_file())
                ET.parse(out/'overview.svg')
                receipt=sha256(out/'stage_complete.json')
                with patch('scripts.run_exploratory_bias_diagnostics.FUNCTIONS',{}):
                    run_stage(e,settings,out,stage,'synthetic-code')
                self.assertEqual(receipt,sha256(out/'stage_complete.json'))
            ep=[r for r in csv_rows(root/'stage6/group_quality_risk.csv') if r['metric']=='Ep_t0.5']
            self.assertTrue(all(r['budget']=='' and r['population_budget_pass']=='' and r['individual_budget_exceed_rate']=='' for r in ep))
            for k,a in before.items():np.testing.assert_array_equal(a,e.scores[k])

    def test_tampered_output_is_rejected(self):
        with TemporaryDirectory() as folder:
            out=Path(folder);e=synthetic_evidence();s=Settings(bootstrap_repeats=3)
            run_stage(e,s,out,1,'synthetic-code')
            (out/'concentration.csv').write_text('changed',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'output changed'):completed(out)

    def test_changed_code_or_configuration_cannot_reuse_run(self):
        with TemporaryDirectory() as folder:
            out=Path(folder);e=synthetic_evidence();s=Settings(bootstrap_repeats=3)
            run_stage(e,s,out,1,'synthetic-code')
            with self.assertRaisesRegex(ValueError,'Contract changed'):
                run_stage(e,s,out,1,'changed-code')
            with self.assertRaisesRegex(ValueError,'Contract changed'):
                immutable_json(out/'stage_config.json',{})

    def test_partial_overview_does_not_claim_all_complete(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);overview(root)
            m=read_json(root/'report_manifest.json')
            self.assertEqual(m['total_stages'],18)
            self.assertEqual(m['complete_stages'],0)
            self.assertFalse(m['all_18_complete'])

    def test_source_change_blocks_completion(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);source=root/'input.txt';source.write_text('before',encoding='utf-8')
            e=synthetic_evidence();e.sources={source.relative_to(ROOT).as_posix():sha256(source)}
            source.write_text('after',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'Input changed'):
                run_stage(e,Settings(bootstrap_repeats=3),root/'out',1,'synthetic-code')
            self.assertFalse((root/'out/stage_complete.json').exists())


def write_synthetic_archive(root):
    """Exercise the real artifact loader against fake files and checksum receipts."""
    e=synthetic_evidence();c=e.ctx;c.graph=root/'data/graph';c.raw=root/'data/raw'
    c.graph.mkdir(parents=True);c.raw.mkdir(parents=True);c.fingerprint='fixture-data'
    lines=[];freq=np.zeros(len(c.q),dtype=int)
    for uid in c.train:
        for ex in e.train_rule[uid,:50]:
            lines.append(f'uid{uid} rec ex{ex}\n');freq[ex]+=1
        lines.append(f'ex0 exfr0.60 uid{uid}\n')
    c.frequency=freq
    (c.graph/'triples.txt').write_text(''.join(lines),encoding='utf-8')
    history=c.raw/'interactions_all.csv'
    with history.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['entity_id','question','split']);w.writeheader()
        w.writerows({'entity_id':f'uid{u}','question':0,'split':'train' if u in c.train else 'test'} for u in range(10))
    write_json(c.graph/'semantic_kg_features/entity_features/learner_pedagogy.json',
        {'learners':{f'uid{u}':{'theta_norm':float(e.ability[u])} for u in range(10)}})
    pairroot=root/'artifacts/debias_context'/c.name;pairroot.mkdir(parents=True)
    np.savez(pairroot/'pairs.npz',evaluation=e.pairs)
    manifest={'source_files':{p.relative_to(root).as_posix():sha256(p) for p in (history,c.graph/'triples.txt')},
        'context_id':'fixture-context','pairs_sha256':sha256(pairroot/'pairs.npz'),
        'contract':{'matching':e.provenance['matching']}}
    write_json(pairroot/'manifest.json',manifest);write_json(pairroot/'matching_audit.json',{})
    roots=[root/'runs/merit',root/'runs/maed',root/'runs/v2']
    write_json(roots[2]/'protocol.json',{'source_hash':'fixture-production'})
    folders={'E0':roots[0]/c.name/'E0/seed2024','M4':roots[1]/c.name/'M4/seed2024',
        'C0':roots[2]/c.name/'C0/seed2024','C4':roots[2]/c.name/'C4/seed2024'}
    for name,path in folders.items():
        path.mkdir(parents=True);(path/'best.pt').write_bytes((name+' fake best').encode())
        (path/'last.pt').write_bytes((name+' fake last').encode())
        marker={'epochs':25,'checkpoints':{p.name:sha256(p) for p in (path/'best.pt',path/'last.pt')}}
        if name=='E0':marker={'epochs':25,'best_sha256':sha256(path/'best.pt')}
        write_json(path/'training_complete.json',marker)
    layouts={'E0':(folders['E0'],'E0'),'M4':(folders['M4']/'best','M4'),
        'C0-A':(folders['C0']/'best/inference_A','C0'),
        'C0-B':(folders['C0']/'best/inference_B','C0'),
        'C4-B':(folders['C4']/'best/inference_B','C4')}
    for name,(path,trained) in layouts.items():
        score=path/'uid_ex_scores.json'
        write_json(score,[{'uid':f'uid{u}','scores':a.tolist()} for u,a in zip(c.test,e.scores[name])])
        np.save(path/'uid_ex_scores.logits.npy',e.scores[name])
        write_json(path/'score_provenance.json',{'score_sha256':sha256(score),
            'checkpoint_sha256':sha256(folders[trained]/'best.pt'),'source_hash':'fixture-production',
            'encoding_mode':'full','logits_sha256':sha256(path/'uid_ex_scores.logits.npy')})
        metrics={**e.metrics[name],'context_hash':c.fingerprint,'test_users':len(c.test)}
        write_json(path/'eval/metrics.json',metrics)
        write_json(path/'eval/evaluation_complete.json',{'metrics_sha256':sha256(path/'eval/metrics.json'),
            'contract':{'scores_sha256':sha256(score),'context_id':manifest['context_id'],
                'pair_hash':manifest['pairs_sha256'],'NOV':'KG4Ex-NOV-Set','Ep_threshold':.5,
                'top_ns':list(range(5,51,5))}})
    audit=folders['C0']/'diagnostics/best_C0';audit.mkdir(parents=True)
    for name,a in e.interventions.items():
        np.save(audit/f'{name}.logits.npy',a);write_json(audit/f'{name}.metrics.json',e.intervention_metrics[name])
    write_json(audit/'mechanism.json',e.mechanism);write_json(audit/'base_encoding.json',{})
    outputs={p.name:sha256(p) for p in audit.iterdir()}
    write_json(audit/'audit_complete.json',{'checkpoint_sha256':sha256(folders['C0']/'best.pt'),
        'source_hash':'fixture-production','outputs':outputs})
    return c,{'evaluation':e.pairs},manifest,roots


class EvidenceLoaderTests(unittest.TestCase):
    def test_real_loader_on_synthetic_archive_and_protocol_tamper(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);c,arrays,manifest,roots=write_synthetic_archive(root)
            with patch('exploratory_bias.evidence.ROOT',root), \
                 patch('debias.prepare.prepared',return_value=(c,arrays,manifest)), \
                 patch('maed_v2.training.source_hash',return_value='fixture-production'):
                e=load_evidence(c.name,*roots)
                self.assertEqual(set(e.scores),{'E0','M4','C0-A','C0-B','C4-B'})
                self.assertGreater(len(e.sources),20)
                self.assertEqual(e.history_users[0],6)
                self.assertEqual(e.item_degree[0],6)
                # A receipt with another NOV definition must never be silently accepted.
                p=roots[0]/c.name/'E0/seed2024/eval/evaluation_complete.json'
                marker=read_json(p);marker['contract']['NOV']='old-NOV';write_json(p,marker)
                with self.assertRaisesRegex(ValueError,'protocol differs'):
                    load_evidence(c.name,*roots)


if __name__=='__main__':unittest.main()
