"""Validate the KC diagnostic without rewriting the original exercise report."""
import argparse
import base64
import csv
import hashlib
from pathlib import Path
import sys
import zipfile

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from debias.io import read_json,sha256,write_json
from debias.metrics import gini,total_variation
from scripts.analyze_e0_paper_fig1 import DEFAULT_RUN
from scripts.validate_e0_paper_fig1 import Contents


def validate(out):
    for receipt in ('data_complete.json','complete.json'):
        for rel,value in read_json(out/receipt)['outputs'].items():
            if sha256(out/rel)!=value:raise ValueError('Saved KC output changed: '+rel)
    for rel,value in read_json(out/'source_manifest.json')['files'].items():
        if sha256(ROOT/rel)!=value:raise ValueError('Input/code changed: '+rel)
    cfg=read_json(out/'config.json')
    if sha256(out.parent/'complete.json')!=cfg['parent_complete_sha256'] or sha256(out.parent/'实验结果.html')!=cfg['parent_report_sha256']:
        raise ValueError('Original exercise report changed')
    dataset_views=0
    for view in cfg['views']:
        for ds in cfg['datasets']:
            folder=out/view/ds;d=read_json(folder/'plot_data.json')
            with (folder/'per_KC.csv').open(encoding='utf-8-sig',newline='') as f:kcs=list(csv.DictReader(f))
            with (folder/'per_student.csv').open(encoding='utf-8-sig',newline='') as f:users=list(csv.DictReader(f))
            for s in d['summaries']:
                n=s['N'];ks=[r for r in kcs if int(r['N'])==n];us=[r for r in users if int(r['N'])==n]
                if len(ks)!=s['active_KCs'] or len(us)!=s['students']:raise ValueError('Denominator mismatch')
                exp={name:np.array([float(r[name+'_exposure']) for r in ks]) for name in ('E0','rule')}
                for name in exp:
                    if abs(gini(exp[name])-s[name+'_KCGini'])>1e-10:raise ValueError('Gini reconciliation failed')
                    if int((exp[name]>0).sum())!=s[name+'_covered_KCs']:raise ValueError('Coverage reconciliation failed')
                    if view!='all_full_associations' and abs(exp[name].sum()-n*s['students'])>1e-7:raise ValueError('Fractional mass lost')
                if abs(total_variation(exp['E0'],exp['rule'])-s['KC_TV_to_rule_aggregate'])>1e-10:raise ValueError('TV mismatch')
                delta=np.array([float(r['E0_minus_rule_share']) for r in ks])
                if abs(delta.sum())>1e-10 or abs(delta[delta>0].sum()-s['KC_TV_to_rule_aggregate'])>1e-10:
                    raise ValueError('Per-KC contributions do not sum to total deviation')
                for name in ('history','E0','rule'):
                    a=np.array([[float(r[name+'_'+c]) for c in 'HMT'] for r in us])
                    if not np.allclose(a.sum(1),1,atol=1e-10,rtol=0):raise ValueError('Student HMT not normalized')
                    if not np.allclose(a.mean(0),[s[name+'_'+c] for c in 'HMT'],atol=1e-10,rtol=0):raise ValueError('Student macro mismatch')
                for curve in d['curves'][str(n)].values():
                    a=np.array(curve)
                    if a[0]!=0 or abs(a[-1]-1)>1e-10 or (np.diff(a)<-1e-10).any():raise ValueError('Invalid CDF')
            dataset_views+=1
    parser=Contents();parser.feed((out/'知识点分析.html').read_text(encoding='utf-8'))
    expected=dataset_views*2
    if len(parser.images)!=expected or len(parser.downloads)!=expected+1:raise ValueError('Missing embedded chart/download')
    hashes={sha256(f) for f in out.rglob('*.png')}|{sha256(f) for f in out.rglob('*.pdf')}|{sha256(out/'知识点统计与复现源码.zip')}
    for url in parser.images+parser.downloads:
        header,payload=url.split(',',1)
        if not header.startswith('data:') or hashlib.sha256(base64.b64decode(payload,validate=True)).hexdigest() not in hashes:
            raise ValueError('Embedded asset differs from saved output')
    with zipfile.ZipFile(out/'知识点统计与复现源码.zip') as z:
        if z.testzip() is not None:raise ValueError('Invalid ZIP')
        for rel in z.namelist():
            if not rel.startswith('复现源码/') and (out/rel).exists():
                if hashlib.sha256(z.read(rel)).hexdigest()!=sha256(out/rel):raise ValueError('ZIP statistics differ')
    result={'dataset_views':dataset_views,'PNG_figures':expected,'PDF_figures':expected,
            'source_and_output_hashes_match':True,'original_exercise_report_unchanged':True,
            'official_E0_KCGini_and_KCCoverage_regression':'passed during analysis',
            'KC_mass_Gini_coverage_TV_and_student_macro_reconciled':True,
            'per_KC_signed_contributions_sum_to_aggregate_TV':True,
            'all_embedded_assets_and_ZIP_verified':True,
            'browser_layout':'not inspected; figure PNG/PDF inspected separately'}
    write_json(out/'quality_checks.json',result)
    receipt=read_json(out/'complete.json')
    receipt['outputs']['quality_checks.json']=sha256(out/'quality_checks.json')
    write_json(out/'complete.json',receipt)
    print(result)


if __name__=='__main__':
    validate(ROOT/'runs/探索性实验'/DEFAULT_RUN/'知识点分析')
