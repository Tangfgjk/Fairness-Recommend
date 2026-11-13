"""Paper tables from completed graph-causal experiments; no model execution."""
from pathlib import Path
import sys
from html import escape

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from debias.io import read_json, sha256, write_json
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

RUN = ROOT / 'runs/graph_causal_20261105'
OUT = ROOT / 'runs/论文格式文档统计/graph_causal_seed2024_20261109'
METRICS = [
    ('Ada', 'Adaptability (Ada)', True),
    ('KG4Ex-NOV-Set', 'Novelty (KG4Ex-NOV-Set)', True),
    ('ItemGini', 'Item exposure Gini', False),
    ('KCGini', 'Knowledge-concept exposure Gini', False),
    ('ItemCoverage', 'Item coverage', True),
    ('KCCoverage', 'Knowledge-concept coverage', True),
    ('UniqueSetRatio', 'Unique recommendation-set ratio', True),
    ('ListJaccardDistance', 'Between-student list Jaccard distance', True),
    ('DED', 'Educational-demand exposure deviation (DED)', False),
]
LEGEND = {
    'A0': 'Frozen C0-B checkpoint, full mastery and forgetting messages.',
    'A1': 'Same checkpoint, mastery messages disabled.',
    'A2': 'Same checkpoint, forgetting messages disabled.',
    'A3': 'Same checkpoint, all neighbor messages disabled.',
    'G0': 'One-layer CompGCN, original graph, equal-weight rec positive sampling.',
    'G1': 'One layer, relation-family normalization and aggregation.',
    'G2': 'Two-step relation-channel propagation, without Q coverage edges.',
    'G3': 'Same depth as G2, with exercise-concept Q coverage edges.',
    'F0': 'G0 with square-root inverse-frequency rec positive sampling.',
    'F1': 'G3 with square-root inverse-frequency rec positive sampling.',
}
NOTES = ('Seed 2024; final epoch 25 for G/F arms. A arms use the archived C0 best checkpoint. '
         'Bold = best and underline = second distinct displayed value within each row; ties retained. '
         'Values rounded to four decimals; no standard deviations. '
         'Higher coverage or diversity alone does not establish better educational quality or fairness. '
         'Ep was not computed in this experiment.')
STYLES = getSampleStyleSheet()
STYLES.add(ParagraphStyle(name='Cell', fontName='Times-Roman', fontSize=10, leading=12, alignment=1))
STYLES.add(ParagraphStyle(name='SmallNote', fontName='Times-Roman', fontSize=9, leading=12))


def highlights(values, higher=True):
    rounded = [round(v, 4) if v is not None else None for v in values]
    distinct = sorted({v for v in rounded if v is not None}, reverse=higher)
    result = []
    for v in rounded:
        text = f'{v:.4f}' if v is not None else 'NA'
        if v is not None and distinct and v == distinct[0]:
            text = '<b>' + text + '</b>'
        elif v is not None and len(distinct) > 1 and v == distinct[1]:
            text = '<u>' + text + '</u>'
        result.append(text)
    return result


def pdf_table(headers, rows, width=744):
    cells = [[Paragraph(escape(str(x)), STYLES['Cell']) for x in headers]]
    cells += [[Paragraph(str(x), STYLES['Cell']) for x in row] for row in rows]
    tab = Table(cells, colWidths=[width/len(headers)]*len(headers), repeatRows=1)
    tab.setStyle(TableStyle([
        ('LINEABOVE', (0,0), (-1,0), 1, colors.HexColor('#24364b')),
        ('LINEBELOW', (0,0), (-1,0), .7, colors.HexColor('#24364b')),
        ('LINEBELOW', (0,-1), (-1,-1), .7, colors.HexColor('#24364b')),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 8), ('BOTTOMPADDING', (0,0), (-1,-1), 8),
    ]))
    return tab


def html_table(headers, rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def footer(canvas, doc):
    canvas.setFont('Times-Roman', 9)
    canvas.setFillColor(colors.HexColor('#52616f'))
    canvas.drawString(48, 25, 'Graph and rec-frequency experiments | seed 2024')
    canvas.drawRightString(794, 25, f'{doc.page}')


def build(dataset):
    metrics = {}; sources = {}
    for arm in ('audit', 'G0', 'G1', 'G2', 'G3', 'F0', 'F1'):
        folder = RUN/dataset/arm/'seed2024'
        receipt = read_json(folder/'complete.json')
        for name, expected in receipt['outputs'].items():
            if sha256(folder/name) != expected:
                raise ValueError(f'Changed completed output: {folder/name}')
        if arm == 'audit':
            for a in ('A0','A1','A2','A3'):
                path=folder/a/'metrics.json'; metrics[a]=read_json(path)
                sources[str(path.relative_to(ROOT))]=sha256(path)
        else:
            path=folder/'metrics.json'; metrics[arm]=read_json(path)
            sources[str(path.relative_to(ROOT))]=sha256(path)
    if len({m['context_hash'] for m in metrics.values()}) != 1:
        raise ValueError('Cohort/context mismatch')
    title = f'{dataset} | Graph and rec-frequency experiments'
    story=[Paragraph(escape(title), STYLES['Title']), Spacer(1,10),
           Paragraph(NOTES, STYLES['SmallNote']), Spacer(1,14)]
    legend_rows=[[k, escape(v)] for k,v in LEGEND.items()]
    story.append(pdf_table(['Arm','Definition'], legend_rows))
    story += [Spacer(1,12), Paragraph('A0-A3 preserve original degrees, self transformations and normalization. '
        'All training arms retain the full original supervised triples. F1 uses the predeclared G3. '
        'CFP is student-macro averaged on matched pairs, ties = 0.5. '
        'CFP near 0.5 means weaker directional preference; neither extreme is a fairness target.', STYLES['SmallNote'])]
    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
          f'<title>{escape(title)}</title>', '<style>body{font:15px/1.7 Georgia,"Microsoft YaHei",serif;color:#172b42;background:#f4f6f8;margin:0}main{max-width:1380px;margin:auto;padding:28px}section,header{background:white;padding:26px 30px;margin-bottom:24px}h1{font-size:28px}h2{font-size:22px}table{border-collapse:collapse;width:100%;font-size:14px;text-align:center;border-top:1.5px solid #34475b;border-bottom:1px solid #34475b}th{border-bottom:1px solid #34475b;padding:14px}td{padding:12px}.scroll{overflow:auto}p{color:#47596b}button{padding:9px 15px}summary{cursor:pointer}@media print{body{background:white}main{padding:0}section{break-before:page}.scroll{overflow:visible}button{display:none}}</style><main>',
          f'<header><h1>{escape(title)}</h1><p>单随机种子2024，无方差。每个指标一张表，最优加粗，次优下划线。并列按显示的四位小数处理。诊断与训练分别排名，CFP只展示数值，不标最优。</p><p>正式NOV为KG4Ex-NOV-Set。本轮没有Ep结果。A组使用旧C0最佳checkpoint，G/F组使用各自第25轮，因此A0与G0应分别作为各自实验的参照。</p><details><summary>模型定义与阅读说明</summary>'+html_table(['Arm','Definition'],legend_rows)+f'<p>{NOTES}</p><p>CFP接近0.5表示单向高频偏好较弱。覆盖率和列表差异越高表示覆盖更广、同质化更弱，但应结合Ada/NOV判断教育质量。严格子集只覆盖部分学生与推荐槽位。</p></details><button onclick="window.print()">打印 / 保存PDF</button></header>']
    number=0
    for section, arms in [('Propagation diagnostics',['A0','A1','A2','A3']),
                           ('Controlled training',['G0','G1','G2','G3','F0','F1'])]:
        for key,label,higher in METRICS:
            number+=1
            caption=f'Table {number}. {section}: {label} ({"higher" if higher else "lower"} is better).'
            data=[]
            for n in range(5,51,5):
                values=[metrics[a]['top_n'][str(n)][key] for a in arms]
                data.append([str(n)]+highlights(values,higher))
            story += [PageBreak(), Paragraph(escape(dataset), STYLES['Heading1']),
                      Paragraph(escape(caption), STYLES['Heading2']),
                      Paragraph('Top-N results; seed 2024. Bold best; underline second best.',STYLES['SmallNote']),
                      Spacer(1,14),pdf_table(['N']+arms,data)]
            html += [f'<section><h2>{escape(caption)}</h2>'+html_table(['N']+arms,data)+'</section>']
        number+=1
        caption=f'Table {number}. {section}: conditional frequency preference (CFP).'
        data=[]
        for arm in arms:
            original=metrics[arm]['CFP']; strict=metrics[arm]['strict_CFP']
            data.append([arm,str(original['users']),str(original['pairs']),f"{original['value']:.4f}",
                         str(strict['users']),str(strict['pairs']),f"{strict['value']:.4f}" if strict['value'] is not None else 'NA'])
        headers=['Arm','Users','Pairs','CFP','Strict users','Strict pairs','Strict CFP']
        note='Strict: identical KC sets and difficulty/discrimination gaps <= 0.10. CFP is not Top-N dependent. No best/second-best ranking.'
        story += [PageBreak(),Paragraph(escape(dataset),STYLES['Heading1']),Paragraph(escape(caption),STYLES['Heading2']),
                  Paragraph(note,STYLES['SmallNote']),Spacer(1,14),pdf_table(headers,data)]
        html += [f'<section><h2>{escape(caption)}</h2><p>{escape(note)}</p>'+html_table(headers,data)+'</section>']
    html.append('</main></html>')
    target=OUT/f'{dataset}_one_metric_per_table'
    target.with_suffix('.html').write_text('\n'.join(html),encoding='utf-8')
    SimpleDocTemplate(str(target.with_suffix('.pdf')),pagesize=landscape(A4),
                      leftMargin=48,rightMargin=48,topMargin=36,bottomMargin=38).build(story,onFirstPage=footer,onLaterPages=footer)
    return sources


if __name__ == '__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    sources={}
    for ds in ('Eedi','algebra2005','XES3G5M-sub-small'):
        sources.update(build(ds));print(ds,flush=True)
    write_json(OUT/'source_manifest.json',{'source_run':'graph_causal_20261105','sources':sources,
        'display_precision':4,'highlighting':'within-row distinct rounded values, ties retained',
        'Ep_computed':False,'ranking_CFP':False})
