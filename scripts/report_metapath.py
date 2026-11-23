"""Standalone one-metric-per-table HTML, and optional PDF when reportlab is installed."""
import argparse
import csv
from html import escape
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from debias.io import ROOT, DATASETS, digest, read_json, sha256, write_json
from metapath_graph import ARMS
from metapath_graph.experiment import DEFAULT_RUN, verify_complete

METRICS = (
    ('Ada','Ada：掌握适配性',True,'推荐习题对应的掌握度乘积与目标0.8的接近程度，越高越好。'),
    ('KG4Ex-NOV-Set','NOV：KG4Ex-NOV-Set',True,'推荐知识点并集相对于历史答对知识点并集的新颖程度，越高越好。'),
    ('ItemGini','习题曝光Gini',False,'习题曝光的集中程度，越低越均匀；均匀不等于教育需求对齐。'),
    ('KCGini','知识点曝光Gini',False,'知识点曝光集中程度，按每题知识点数分摊曝光，越低越均匀。'),
    ('ItemCoverage','习题覆盖率',True,'获得推荐曝光的习题占候选题库比例，越高覆盖越广。'),
    ('KCCoverage','知识点覆盖率',True,'获得曝光的有效知识点比例，越高覆盖越广。'),
    ('DED','DED：教育需求曝光偏离',False,'模型曝光与规则需求参照分布的总变差距离，越低越接近需求参照。'),
    ('UniqueSetRatio','不同推荐题集比例',True,'不同无序Top-N题集数量/学生数，越高题集越不重复。'),
    ('ListJaccardDistance','学生间列表距离',True,'学生Top-N题集两两Jaccard距离均值，越高差异越大。'),
)
LABELS={'MP0':'六关系同图、普通两层CompGCN混合传播；受控基线',
        'MP1':'四元路径分别编码，学生与习题侧均为有效路径等权融合',
        'MP2':'同MP1路径编码，学生侧学习融合权重；习题侧仍等权'}


def highlighted(values, higher):
    rounded=[round(v,4) for v in values]
    levels=sorted(set(rounded),reverse=higher)
    cells=[]
    for v,r in zip(values,rounded):
        text=f'{v:.4f}'
        cells.append(f'<b>{text}</b>' if r==levels[0] else f'<u>{text}</u>' if len(levels)>1 and r==levels[1] else text)
    return cells


def quality_comparison(row, baseline):
    da,dn=row['Ada']-baseline['Ada'],row['KG4Ex-NOV-Set']-baseline['KG4Ex-NOV-Set']
    ea,en=row['Ada_delta_vs_E0'],row['KG4Ex-NOV-Set_delta_vs_E0']
    return {'Ada_delta_vs_MP0':da,'KG4Ex-NOV-Set_delta_vs_MP0':dn,
            'quality_pass_vs_MP0':da>=-.01-1e-12 and dn>=-.03-1e-12,
            'Ada_delta_vs_E0':ea,'KG4Ex-NOV-Set_delta_vs_E0':en,
            'quality_pass_vs_E0':ea>=-.01-1e-12 and en>=-.03-1e-12}


def render(ds, models):
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        f'<title>{escape(ds)} 元路径实验</title>',
        '<style>body{font:16px/1.8 "Microsoft YaHei",sans-serif;color:#203249;margin:30px auto;max-width:1200px;padding:0 20px}table{width:100%;border-collapse:collapse;border-top:2px solid #30485f;border-bottom:1px solid #30485f;margin:16px 0}td,th{text-align:center;padding:9px}thead{border-bottom:1px solid #30485f}tbody tr:nth-child(even){background:#f5f7fa}section{margin:35px 0}.bad{color:#a62525}@media print{@page{size:A4 landscape}section{break-before:page}body{max-width:none;margin:10mm}}</style>',
        f'<h1>{escape(ds)}：元路径约束CompGCN</h1><p>seed 2024；25轮；最后完整轮；同一排序的Top-5～50前缀；无方差。最优加粗、次优下划线，显示四位小数并列。Ep本轮未计算。</p>',
        '<table><thead><tr><th>模型</th><th>含义</th></tr></thead><tbody>'+''.join(f'<tr><td>{a}</td><td>{LABELS[a]}</td></tr>' for a in ARMS)+'</tbody></table>',
        '<p>P1掌握—内容；P2遗忘；P3答对历史—内容；P4答错历史—内容。所有模型使用同一六关系图和原完整三元组BCE。知识点公共分支保留辅助监督；MP2仅学生侧学习路径权重。无新增公平损失，注意力不代表因果贡献。</p>']
    for key,label,higher,meaning in METRICS:
        parts += [f'<section><h2>{escape(label)} {"↑" if higher else "↓"}</h2><p>{escape(meaning)}</p><table><thead><tr><th>N</th>'+''.join(f'<th>{a}</th>' for a in ARMS)+'</tr></thead><tbody>']
        for n in range(5,51,5):
            values=[models[a]['top_n'][str(n)][key] for a in ARMS]
            parts += [f'<tr><td>{n}</td>'+''.join(f'<td>{v}</td>' for v in highlighted(values,higher))+'</tr>']
        parts += ['</tbody></table></section>']
    parts += ['<section><h2>逐N质量变化</h2><p>参考预算：Ada绝对下降不超过0.01，NOV绝对下降不超过0.03。预算不是训练硬约束；相对MP0和历史E0分别报告。</p><table><thead><tr><th>N</th><th>模型</th><th>ΔAda/MP0</th><th>ΔNOV/MP0</th><th>通过/MP0</th><th>ΔAda/E0</th><th>ΔNOV/E0</th><th>通过/E0</th></tr></thead><tbody>']
    for n in range(5,51,5):
        b=models['MP0']['top_n'][str(n)]
        for arm in ARMS:
            v=models[arm]['top_n'][str(n)]
            q=quality_comparison(v,b)
            parts += [f'<tr><td>{n}</td><td>{arm}</td><td>{q["Ada_delta_vs_MP0"]:+.4f}</td><td>{q["KG4Ex-NOV-Set_delta_vs_MP0"]:+.4f}</td><td>{q["quality_pass_vs_MP0"]}</td><td>{q["Ada_delta_vs_E0"]:+.4f}</td><td>{q["KG4Ex-NOV-Set_delta_vs_E0"]:+.4f}</td><td>{q["quality_pass_vs_E0"]}</td></tr>']
    return '\n'.join(parts+['</tbody></table><p>主要观察DED降低、列表距离提高。Gini与覆盖为辅助；单种子不支持稳定性或显著性结论。</p></section></html>'])


def write_pdf(path, ds, models):
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))
    width,height=landscape(A4)
    c=canvas.Canvas(str(path),pagesize=(width,height))
    for key,label,higher,meaning in METRICS:
        c.setFont('STSong-Light',16);c.drawString(40,height-42,ds+' | '+label)
        c.setFont('STSong-Light',10);c.drawString(40,height-65,meaning)
        c.drawString(40,height-85,'seed2024；25轮；最优加粗、次优下划线；并列按四位小数。')
        for i,arm in enumerate(ARMS):c.drawString(40,height-104-15*i,arm+'：'+LABELS[arm])
        xs=[65,270,470,670];y=height-166
        c.line(40,y+18,width-40,y+18)
        for x,name in zip(xs,['N',*ARMS]):c.drawString(x,y,name)
        c.line(40,y-10,width-40,y-10)
        for n in range(5,51,5):
            y-=27;c.drawString(xs[0],y,str(n))
            vals=[models[a]['top_n'][str(n)][key] for a in ARMS]
            levels=sorted({round(v,4) for v in vals},reverse=higher)
            for x,v in zip(xs[1:],vals):
                text=f'{v:.4f}';rank=levels.index(round(v,4))
                c.setFont('Helvetica-Bold' if rank==0 else 'Helvetica',10);c.drawString(x,y,text)
                if rank==1:c.line(x,y-2,x+pdfmetrics.stringWidth(text,'Helvetica',10),y-2)
            c.setFont('STSong-Light',10)
        c.line(40,y-12,width-40,y-12);c.showPage()
    c.save()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',default=DEFAULT_RUN)
    parser.add_argument('--pdf',action='store_true',help='Requires reportlab in this interpreter')
    args=parser.parse_args()
    import re
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.run_id):raise ValueError('Invalid run ID')
    out=ROOT/'runs/论文格式文档统计'/args.run_id;out.mkdir(parents=True,exist_ok=True)
    sources={};flat=[];quality_rows=[]
    for ds in DATASETS:
        models={};common=[];graphs=[];initials=[]
        for arm in ARMS:
            folder=ROOT/'runs'/args.run_id/ds/arm/'seed2024'
            if not verify_complete(folder):raise ValueError(f'Incomplete experiment: {folder}')
            cfg=read_json(folder/'run_config.json')
            common.append({k:v for k,v in cfg.items() if k!='arm'})
            graphs.append(read_json(folder/'initialization.json')['graph_sha256'])
            initials.append(read_json(folder/'initialization.json')['shared_state_sha256'])
            models[arm]=read_json(folder/'metrics.json')
            sources[str(folder.relative_to(ROOT))]=sha256(folder/'complete.json')
        if not all(c==common[0] for c in common) or len(set(graphs))!=1 or len(set(initials))!=1:raise ValueError('Cross-arm graph/initialization/protocol mismatch')
        for arm in ARMS:
            for n in range(5,51,5):
                row=models[arm]['top_n'][str(n)]
                q={'dataset':ds,'model':arm,'N':n,**quality_comparison(row,models['MP0']['top_n'][str(n)])}
                quality_rows.append(q)
                flat.append({**q,**{k:row[k] for k,*_ in METRICS}})
        (out/f'{ds}_one_metric_per_table.html').write_text(render(ds,models),encoding='utf-8')
        if args.pdf:write_pdf(out/f'{ds}_one_metric_per_table.pdf',ds,models)
    with (out/'all_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    with (out/'quality_budget.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(quality_rows[0]));writer.writeheader();writer.writerows(quality_rows)
    write_json(out/'source_manifest.json',sources)
    print(out)


if __name__=='__main__':main()
