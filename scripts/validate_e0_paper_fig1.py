"""Check source immutability, output reconciliation, and embedded downloads."""
import argparse
import base64
import csv
import hashlib
from html.parser import HTMLParser
import io
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from debias.io import read_json,sha256,write_json
from scripts.analyze_e0_paper_fig1 import DEFAULT_RUN


class Contents(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images=[]
        self.downloads=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag=='img':self.images.append(attrs['src'])
        if tag=='a' and 'download' in attrs:self.downloads.append(attrs['href'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',default=DEFAULT_RUN)
    args=p.parse_args()
    out=ROOT/'runs/探索性实验'/args.run_id
    for receipt_name in ('data_complete.json','complete.json'):
        for rel,value in read_json(out/receipt_name)['outputs'].items():
            if sha256(out/rel)!=value:raise ValueError('Output changed: '+rel)
    for rel,value in read_json(out/'source_manifest.json')['files'].items():
        if sha256(ROOT/rel)!=value:raise ValueError('Source changed: '+rel)
    count=0
    for folder in sorted(out.glob('*/*')):
        if not (folder/'plot_data.json').exists():continue
        d=read_json(folder/'plot_data.json')
        with (folder/'per_student.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        summaries={r['N']:r for r in d['summaries']}
        for n in (10,50):
            sub=[r for r in rows if int(r['N'])==n]
            if len(sub)!=summaries[n]['test_students']:raise ValueError('Student denominator mismatch')
            for name in ('history','E0','rule'):
                vals=np.array([[float(r[name+'_'+c]) for c in 'HMT'] for r in sub])
                if not np.allclose(vals.sum(1),1,atol=1e-12,rtol=0):raise ValueError('Profile does not sum to one')
                key='history_macro' if name=='history' else name
                if not np.allclose(vals.mean(0),[summaries[n][key+'_'+c] for c in 'HMT'],atol=1e-12,rtol=0):
                    raise ValueError('Student macro summary mismatch')
            groups=[r for r in d['group_summary'] if r['N']==n]
            if sum(r['students'] for r in groups)!=len(sub):raise ValueError('Group denominator mismatch')
            for c in 'HMT':
                weighted=sum(r['students']*r['E0_'+c] for r in groups)/len(sub)
                if abs(weighted-summaries[n]['E0_'+c])>1e-12:raise ValueError('Groups do not reconcile')
            for curve in d['curves'][str(n)].values():
                a=np.array(curve)
                if a[0]!=0 or abs(a[-1]-1)>1e-12 or (np.diff(a)<-1e-12).any():raise ValueError('Invalid CDF')
        count+=1
    expected=len(read_json(out/'config.json')['datasets'])*3
    if count!=expected:raise ValueError('Missing dataset/view results')
    parser=Contents()
    parser.feed((out/'实验结果.html').read_text(encoding='utf-8'))
    if len(parser.images)!=expected*2 or len(parser.downloads)!=expected*2+1:raise ValueError('Missing embedded assets')
    asset_hashes={sha256(f) for f in out.rglob('*.png')}|{sha256(f) for f in out.rglob('*.pdf')}|{sha256(out/'统计数据与复现源码.zip')}
    for url in parser.images+parser.downloads:
        header,payload=url.split(',',1)
        if not header.startswith('data:') or ';base64' not in header:raise ValueError('Nonembedded asset')
        if hashlib.sha256(base64.b64decode(payload,validate=True)).hexdigest() not in asset_hashes:
            raise ValueError('Embedded asset differs from saved file')
    with zipfile.ZipFile(out/'统计数据与复现源码.zip') as z:
        if z.testzip() is not None:raise ValueError('Broken ZIP')
        for name in z.namelist():
            if not name.startswith('复现源码/') and (out/name).exists():
                if hashlib.sha256(z.read(name)).hexdigest()!=sha256(out/name):raise ValueError('ZIP data mismatch')
    result={'dataset_views':count,'PNG_figures':len(parser.images),'embedded_PDFs':len(parser.downloads)-1,
            'all_input_and_output_hashes_match':True,'student_and_group_reconciliation':True,
            'all_curves_monotonic_and_complete':True,'embedded_assets_match_saved_files':True,
            'ZIP_integrity_and_data_match':True,
            'HTML_browser_preview':'file protocol unavailable in browser tool; no browser-layout pass claimed'}
    write_json(out/'quality_checks.json',result)
    receipt=read_json(out/'complete.json')
    receipt['outputs']['quality_checks.json']=sha256(out/'quality_checks.json')
    write_json(out/'complete.json',receipt)
    print(result)


if __name__=='__main__':main()
