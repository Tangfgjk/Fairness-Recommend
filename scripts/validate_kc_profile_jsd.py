"""Independent SciPy JSD regression over all archived model rankings and N."""
import base64
import csv
from collections import defaultdict
import hashlib
from pathlib import Path
import sys
import zipfile
import numpy as np
from scipy.special import rel_entr

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from debias.io import read_json,sha256,write_json
from scripts.run_final_dropzero_three_seeds import dataset_config
from scripts.validate_e0_paper_fig1 import Contents


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def validate(out):
    for receipt in ('data_complete.json','complete.json'):
        for rel,value in read_json(out/receipt)['outputs'].items():
            path=(out/rel) if receipt=='data_complete.json' else ROOT/rel
            if sha256(path)!=value:raise ValueError('Changed output: '+str(path))
    for rel,value in read_json(out/'source_manifest.json')['files'].items():
        if sha256(ROOT/rel)!=value:raise ValueError('Changed input: '+rel)
    cfg=read_json(out/'config.json');inventory=read_csv(out/'model_inventory.csv');summary=read_csv(out/'all_models_all_N.csv')
    lookup={(r['dataset'],r['model'],int(r['N'])):r for r in summary}
    maxerr=0.;cases=0;student_rows=0
    for ds in cfg['datasets']:
        data=np.load(out/ds/'fixed_reference_profiles.npz',allow_pickle=False)
        uids=data['uids'];rule=data['rule_Top50']
        q=np.loadtxt(dataset_config(ds).graph/'Q.txt',delimiter=',')
        # Reconcile the actual per-student CSV, not just the same summary array.
        sums=defaultdict(float);counts=defaultdict(int);sample={}
        sample_ids=set(uids[[0,len(uids)//2,len(uids)-1]].tolist())
        for r in read_csv(out/ds/'per_student_JSD.csv'):
            student_rows+=1
            for ref in ('need','history','wrong'):
                key=(r['model'],int(r['N']),ref)
                if r['JSD_'+ref]!='':sums[key]+=float(r['JSD_'+ref]);counts[key]+=1
                if int(r['uid']) in sample_ids:sample[r['model'],int(r['N']),int(r['uid']),ref]=None if r['JSD_'+ref]=='' else float(r['JSD_'+ref])
        for entry in [r for r in inventory if r['dataset']==ds]:
            m=entry['model'];folder=ROOT/entry['folder']
            metric_path=folder/('metrics.json' if (folder/'metrics.json').exists() else 'eval/metrics.json')
            archive=read_json(metric_path)
            if [r['uid'] for r in archive['ranked_top50']]!=uids.tolist():raise ValueError('UID order changed')
            rank=np.array([r['exercises'] for r in archive['ranked_top50']])
            for n in cfg['top_ns']:
                # Deliberately use the archived rankings and expanded Q, not production list_exposure.
                selected=q[rank[:,:n]]
                exposure=(selected/selected.sum(2,keepdims=True)).sum(1)
                rs=q[rule[:,:n]]
                refs={'need':(rs/rs.sum(2,keepdims=True)).sum(1),
                      'history':data['history_counts'],'wrong':data['wrong_counts']}
                row=lookup[ds,m,n]
                for ref,p in refs.items():
                    valid=p.sum(1)>0
                    value=np.full(len(p),np.nan)
                    pn=p[valid]/p[valid].sum(1,keepdims=True)
                    qn=exposure[valid]/exposure[valid].sum(1,keepdims=True)
                    midpoint=(pn+qn)/2
                    # SciPy's JS distance takes a sqrt; near-identical distributions
                    # can produce tiny negative rounding error before that sqrt.
                    # Independent relative-entropy primitives compute divergence directly.
                    divergence=(rel_entr(pn,midpoint)+rel_entr(qn,midpoint)).sum(1)/(2*np.log(2))
                    if not np.isfinite(divergence).all() or (divergence < -1e-12).any():raise ValueError('Nonfinite or negative independent JSD')
                    value[valid]=np.maximum(divergence,0)
                    key=m,n,ref
                    if counts[key]!=int(valid.sum()) or int(row[ref+'_eligible_students'])!=int(valid.sum()):raise ValueError('Eligible cohort differs')
                    if valid.any():
                        expected=value[valid].mean();error=abs(expected-float(row['JSD_'+ref]));maxerr=max(maxerr,error)
                        if error>1e-11 or abs(sums[key]/counts[key]-expected)>1e-11:raise ValueError('Independent JSD/CSV regression failed')
                    for i,u in enumerate(uids):
                        if int(u) not in sample_ids:continue
                        saved=sample[m,n,int(u),ref]
                        if valid[i] and (saved is None or abs(saved-value[i])>1e-11):raise ValueError('Student-level regression failed')
                        if not valid[i] and saved is not None:raise ValueError('Missing reference incorrectly scored')
                    if m=='Rule' and ref=='need' and np.max(np.abs(value[valid]))>1e-12:raise ValueError('Rule demand self-check failed')
                    cases+=1
                for key in ('Ada','KG4Ex-NOV-Set'):
                    if abs(float(row[key])-archive['top_n'][str(n)][key])>1e-12:raise ValueError('Archived education metric differs')
    paper=ROOT/read_json(out/'report_location.json')['directory']
    parser=Contents();parser.feed((paper/'统计结果.html').read_text(encoding='utf-8'))
    if len(parser.images)!=3 or len(parser.downloads)!=4:raise ValueError('Missing report assets')
    hashes={sha256(f) for f in paper.rglob('*.png')}|{sha256(f) for f in paper.rglob('*.pdf')}|{sha256(paper/'知识点JSD统计与复现源码.zip')}
    for url in parser.images+parser.downloads:
        header,payload=url.split(',',1)
        if not header.startswith('data:') or hashlib.sha256(base64.b64decode(payload,validate=True)).hexdigest() not in hashes:
            raise ValueError('Embedded asset mismatch')
    with zipfile.ZipFile(paper/'知识点JSD统计与复现源码.zip') as z:
        if z.testzip() is not None:raise ValueError('ZIP corrupted')
        for name in z.namelist():
            if not name.startswith('复现源码/') and (out/name).is_file():
                if hashlib.sha256(z.read(name)).hexdigest()!=sha256(out/name):raise ValueError('ZIP evidence differs')
    result={'datasets':len(cfg['datasets']),'model_dataset_results':len(inventory),'model_N_summary_rows':len(summary),
        'student_N_model_rows':student_rows,'independent_SciPy_reference_cases':cases,'max_independent_mean_JSD_error':maxerr,
        'all_source_and_output_hashes_match':True,'eligible_cohorts_and_per_student_csv_checked':True,
        'Rule_need_zero_is_definition_check':True,'education_metrics_unchanged':True,
        'embedded_images_PDF_and_ZIP_verified':True,'browser_layout':'not inspected; scientific plot inspection separate'}
    write_json(out/'quality_checks.json',result)
    receipt=read_json(out/'complete.json')
    receipt['outputs'][(out/'quality_checks.json').relative_to(ROOT).as_posix()]=sha256(out/'quality_checks.json')
    write_json(out/'complete.json',receipt)
    print(result,flush=True)


if __name__=='__main__':validate(ROOT/'runs/探索性实验/kc_profile_jsd_seed2024_20261128')
