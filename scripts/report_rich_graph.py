"""One metric per table, all Top-N and quality deltas versus R0."""
import argparse
import sys
from pathlib import Path
from html import escape
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from debias.io import DATASETS, read_json, sha256, write_json
from rich_graph import ARMS

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',default='rich_graph_seed2024_20261113');a=p.parse_args()
    if not a.run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in a.run_id):raise ValueError('Invalid run ID')
    out=ROOT/'runs/论文格式文档统计'/a.run_id;out.mkdir(parents=True,exist_ok=True)
    sources={}
    names={'Ada':'Ada ↑','KG4Ex-NOV-Set':'NOV (KG4Ex-NOV-Set) ↑','ItemGini':'习题Gini ↓','KCGini':'知识点Gini ↓','ItemCoverage':'习题覆盖率 ↑','KCCoverage':'知识点覆盖率 ↑','UniqueSetRatio':'不同题集比例 ↑','ListJaccardDistance':'学生间列表距离 ↑','DED':'教育需求曝光偏离 DED ↓'}
    for ds in DATASETS:
        models={}
        for arm in ARMS:
            folder=ROOT/'runs'/a.run_id/ds/arm/'seed2024'
            receipt=read_json(folder/'complete.json')
            if not all(sha256(folder/n)==v for n,v in receipt['outputs'].items()):raise ValueError('Changed completed run')
            models[arm]=read_json(folder/'metrics.json');sources[str(folder.relative_to(ROOT))]=sha256(folder/'complete.json')
        if len({m['context_hash'] for m in models.values()})!=1:raise ValueError('Mixed contexts')
        html=['<meta charset="utf-8"><style>body{font:15px Arial;margin:30px}table{border-collapse:collapse;width:100%;margin-bottom:25px}td,th{padding:9px;border-bottom:1px solid #ccc;text-align:right}</style>',f'<h1>{escape(ds)}：丰富教育图实验</h1>','<p>seed2024；单种子无方差；R0基础两层Q图，R1加习题关联，R2加知识点关联，R3两类关联，R4加对错历史，R5全部关系。沿用原实体特征。↑越高越好，↓越低越好。并列最优加粗、次优加下划线。Eedi R2无新增边，复用R0结果。未计算Ep。</p>']
        for key,title in names.items():
            html += ['<h2>'+title+'</h2><table><tr><th>N</th>'+''.join('<th>'+x+'</th>' for x in ARMS)+'</tr>']
            for n in range(5,51,5):
                vals=[models[x]['top_n'][str(n)][key] for x in ARMS]
                distinct=sorted({round(v,4) for v in vals},reverse='↑' in title)
                cells=[]
                for v in vals:
                    s=f'{v:.4f}'
                    if round(v,4)==distinct[0]:s='<b>'+s+'</b>'
                    elif len(distinct)>1 and round(v,4)==distinct[1]:s='<u>'+s+'</u>'
                    cells.append('<td>'+s+'</td>')
                html+=['<tr><td>'+str(n)+'</td>'+''.join(cells)+'</tr>']
            html+=['</table>']
        html+=['<h2>相对R0的质量变化（逐N）</h2><table><tr><th>N</th><th>模型</th><th>ΔAda</th><th>ΔNOV</th><th>预算通过</th></tr>']
        for n in range(5,51,5):
            for arm in ARMS:
                v=models[arm]['top_n'][str(n)];b=models['R0']['top_n'][str(n)]
                da=v['Ada']-b['Ada'];dn=v['KG4Ex-NOV-Set']-b['KG4Ex-NOV-Set']
                html += [f'<tr><td>{n}</td><td>{arm}</td><td>{da:+.4f}</td><td>{dn:+.4f}</td><td>{da>=-.01-1e-12 and dn>=-.03-1e-12}</td></tr>']
        html+=['</table>'];(out/f'{ds}_one_metric_per_table.html').write_text('\n'.join(html),encoding='utf-8')
    write_json(out/'source_manifest.json',sources);print(out)

if __name__=='__main__':main()
