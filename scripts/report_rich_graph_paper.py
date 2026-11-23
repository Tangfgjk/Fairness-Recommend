"""Publish verified rich-graph tables and a Chinese interpretation; no training."""
import sys
from pathlib import Path
from html import escape
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from debias.io import read_json,write_json,sha256
from report_graph_causal_paper import METRICS,highlights,pdf_table,html_table,STYLES
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,Table,TableStyle
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.pagesizes import A4,landscape
from reportlab.lib import colors

RUN=ROOT/'runs/rich_graph_seed2024_20261113'
OUT=ROOT/'runs/论文格式文档统计/rich_graph_seed2024_20261113/论文版_20261117'
DATASETS=('Eedi','algebra2005','XES3G5M-sub-small')
ARMS=('R0','R1','R2','R3','R4','R5')
LABELS={
 'R0':'两层CompGCN+ConvE基础图：掌握、遗忘、习题覆盖知识点。',
 'R1':'R0 + 共享知识点的习题关联。',
 'R2':'R0 + 共同出现在习题中的知识点共现关联。',
 'R3':'R0 + 上述两类Q派生关联。',
 'R4':'R0 + 学生曾答对、曾答错习题的历史关系。',
 'R5':'R0 + 两类Q派生关联 + 对错历史关系。'}
DEFS=[
 ('Ada','越高越好；单题1−|0.8−相关KC掌握度乘积|，先题目平均再学生平均。'),
 ('KG4Ex-NOV-Set','越高越好；Top-N知识点并集与学生历史答对知识点集合的1−Jaccard。'),
 ('ItemGini / KCGini','越低表示习题/知识点曝光越均衡；知识点曝光按题目包含的KC数量分摊。'),
 ('ItemCoverage / KCCoverage','越高表示获得曝光的习题/有效知识点占比越大。'),
 ('UniqueSetRatio','越高表示不同推荐题集数占测试学生数的比例越大；忽略题目顺序。'),
 ('ListJaccardDistance','越高表示不同学生推荐题集的平均Jaccard距离越大，同质化越弱。'),
 ('DED','越低越接近原教育规则Top-N的习题曝光分布；采用总变差距离。')]
pdfmetrics.registerFont(TTFont('CN','C:/Windows/Fonts/simsun.ttc'))
pdfmetrics.registerFont(TTFont('CNBold','C:/Windows/Fonts/simhei.ttf'))
pdfmetrics.registerFontFamily('CN',normal='CN',bold='CNBold',italic='CN',boldItalic='CNBold')
BODY=ParagraphStyle('CNBody',fontName='CN',fontSize=10.5,leading=17,spaceAfter=9)
H1=ParagraphStyle('CNTitle',parent=BODY,fontName='CNBold',fontSize=19,leading=27,spaceAfter=16)
H2=ParagraphStyle('CNHead',parent=BODY,fontName='CNBold',fontSize=13,leading=20,spaceBefore=10)
CELL=ParagraphStyle('CNCell',parent=BODY,fontSize=9,leading=14,spaceAfter=0)
CSS='body{font:15px/1.8 Georgia,"Microsoft YaHei",serif;color:#203249;background:#f2f5f8;margin:0}main{max-width:1250px;margin:auto;padding:30px}header,section{background:white;padding:28px;margin:0 0 24px}table{width:100%;border-collapse:collapse;border-top:1.5px solid #33485c;border-bottom:1px solid #33485c;text-align:center}th{border-bottom:1px solid #33485c;padding:12px}td{padding:10px}.scroll{overflow:auto}p{color:#40556b}@media print{body{background:white}section{break-before:page}main{padding:0}}'

def para(text,style=BODY):return Paragraph(text,style)
def cn_table(headers,rows,width):
    values=[[para(escape(str(x)),CELL) for x in row] for row in [headers]+rows]
    t=Table(values,colWidths=width,repeatRows=1)
    t.setStyle(TableStyle([('LINEABOVE',(0,0),(-1,0),.9,colors.HexColor('#30485f')),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#30485f')),('LINEBELOW',(0,-1),(-1,-1),.6,colors.HexColor('#30485f')),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8)]))
    return t

def footer(c,d):
    c.setFont('CN',8);c.setFillColor(colors.HexColor('#53677b'))
    c.drawString(42,23,'丰富教育图实验 | seed 2024 | 2026-11-17')
    c.drawRightString(d.pagesize[0]-42,23,str(d.page))

def doc(path,story,wide=True):
    SimpleDocTemplate(str(path),pagesize=landscape(A4) if wide else A4,leftMargin=48,rightMargin=48,topMargin=35,bottomMargin=40).build(story,onFirstPage=footer,onLaterPages=footer)

def load():
    models={};sources={}
    for ds in DATASETS:
        models[ds]={};configs=[]
        for arm in ARMS:
            folder=RUN/ds/arm/'seed2024';r=read_json(folder/'complete.json')
            for name,h in r['outputs'].items():
                if sha256(folder/name)!=h:raise ValueError('Changed output '+str(folder/name))
            m=read_json(folder/'metrics.json');models[ds][arm]=m
            cfg=read_json(folder/'run_config.json');configs.append({k:v for k,v in cfg.items() if k!='arm'})
            sources[str(folder.relative_to(ROOT))]=sha256(folder/'complete.json')
        assert all(c==configs[0] for c in configs)
        assert len({m['context_hash'] for m in models[ds].values()})==1
    return models,sources

def build_tables(ds,m):
    story=[para(ds+'：丰富教育图实验',H1),para('模型与实验协议',H2),
        para('单随机种子2024；25轮；原SemanticConvE特征输入与完整监督三元组；两层CompGCN + ConvE。各组共享现有能力、难度、区分度、习题语义等输入，本轮改变图关系。'),
        cn_table(['模型','定义'],list(LABELS.items()),[70,674]),Spacer(1,14),
        para('Q派生关系按正Jaccard相似度取每节点最多10个邻居，再作无向并集，传播使用二值边。历史边按学生、题目和结果去重，不包含次数或时间权重。'),
        para('Eedi的知识点共现通道为空，R2复用R0，不是独立训练证据。Eedi R1和R3也具有相同实际图，独立训练结果不同；配置deterministic=False，不能将差异归因于KC共现边。'),
        para('每指标一张表；Top-5至50；无方差；同一N最优加粗、次优加下划线，按显示四位小数处理并列。原始完整精度保留在metrics.json中。Ep未在本轮计算。'),
        PageBreak(),para(ds+'：指标阅读说明',H1),cn_table(['指标','解释'],DEFS,[160,584]),Spacer(1,16),
        para('覆盖更广、列表差异更大与更接近需求参照是不同目标。DED参照同时涉及掌握和遗忘，Ada单独提高不保证DED降低。'),
        para('质量预算：相对本轮R0逐N检查 ΔAda ≥ −0.01、ΔNOV ≥ −0.03；参考预算用于判断取舍，不是训练损失中的硬约束。单种子结果不能证明稳定增益。')]
    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',f'<title>{ds} Rich graph</title><style>{CSS}</style><main>',f'<header><h1>{ds}：丰富教育图实验</h1><p>seed2024；25轮；每个指标一张表，无方差；最优加粗、次优下划线，显示四位小数并列。Ep未计算。</p>'+html_table(['模型','定义'],[[a,escape(LABELS[a])] for a in ARMS])+html_table(['指标','含义'],DEFS)+'<p>Eedi R2复用R0；R1/R3为同图独立运行，差异不能归因为KC边。质量预算相对R0，完整结果与单种子解释边界见总结。</p></header>']
    for number,(key,label,higher) in enumerate(METRICS,1):
        caption=f'Table {number}. {ds}: {label} ({"higher" if higher else "lower"} is better).'
        rows=[[str(n)]+highlights([m[a]['top_n'][str(n)][key] for a in ARMS],higher) for n in range(5,51,5)]
        story += [PageBreak(),para(ds,H1),Paragraph(escape(caption),STYLES['Heading2']),para('Top-N；seed2024；最优加粗，次优加下划线。'),Spacer(1,15),pdf_table(['N']+list(ARMS),rows)]
        html += ['<section><h2>'+escape(caption)+'</h2>'+html_table(['N']+list(ARMS),rows)+'</section>']
    rows=[]
    for arm in ARMS:
        da=[m[arm]['top_n'][str(n)]['Ada']-m['R0']['top_n'][str(n)]['Ada'] for n in range(5,51,5)]
        dn=[m[arm]['top_n'][str(n)]['KG4Ex-NOV-Set']-m['R0']['top_n'][str(n)]['KG4Ex-NOV-Set'] for n in range(5,51,5)]
        fail=lambda v,t:', '.join(str(n) for n,x in zip(range(5,51,5),v) if x < -t-1e-12) or 'None'
        rows.append([arm,f'{min(da):+.4f}',fail(da,.01),f'{min(dn):+.4f}',fail(dn,.03)])
    headers=['Model','Min delta Ada','Ada failed N','Min delta NOV','NOV failed N']
    story += [PageBreak(),para(ds+'：质量预算检查',H1),para('相对本轮R0；逐N验收；不通过位置完整保留。'),pdf_table(headers,rows)]
    html+=['<section><h2>相对R0质量预算检查</h2>'+html_table(headers,rows)+'</section></main></html>']
    stem=OUT/f'{ds}_one_metric_per_table'
    doc(stem.with_suffix('.pdf'),story);stem.with_suffix('.html').write_text('\n'.join(html),encoding='utf-8')

SUMMARY=[
 ('实验结论与范围',[
 '三个数据集、单随机种子2024、17次实际训练均完成25轮，共18个逻辑结果。Eedi R2因无KC共现边复用R0。已校验完成记录列出的全部文件哈希。本轮没有启动新训练或修改原始结果。',
 '核心结论：新增关系具有数据集与推荐长度依赖；完整R5尚不能替代R0作为统一主模型。较小Ada/NOV损失可以接受，但应同时有明确的曝光或推荐差异收益。',
 'R1=习题关联；R2=知识点共现；R3=两类关联；R4=对错历史；R5=全部关系。原能力、IRT与语义特征共享，正式模块归因相对本轮重跑R0。']),
 ('Eedi：局部多样性收益，需求对齐下降',[
 'R5相对R0的Ada平均下降0.0037，最差位置下降0.0065，Ada/NOV全部N均在预算内。不同题集比例在9/10个N提高。',
 '但DED在全部N变差。Top-10：Ada 0.7040→0.6991，DED 0.3479→0.3863，习题覆盖51.79%→55.70%。覆盖改善仅在N=5、10、15，N≥20下降，不能只展示Top-10覆盖收益。',
 'R4单独加历史边也使DED在全部N变差。当前证据不支持增加历史关系能稳定改善需求曝光分配。']),
 ('Algebra2005：轻量结构更值得保留',[
 'R1在N=15至50的DED、习题覆盖和列表距离全部改善；质量全部N通过预算。N=50：ΔAda=-0.0024、ΔNOV=-0.0120、ΔDED=-0.0035、习题覆盖增加2.40个百分点。',
 '但R1在Top-5/10更集中。Top-10列表距离0.7956→0.7155，DED 0.4660→0.4833；较小推荐长度的损失不能被平均改善掩盖。',
 'R5的习题/KC覆盖在全部N提高，列表距离在9/10个N提高，但N=25、30、35、40、45、50的Ada下降超过0.01，最大0.0126。R4也在N=5、25、30、35、40超Ada预算。所有组NOV均通过0.03预算。']),
 ('XES：表示收益与曝光收益应分开',[
 'R2在全部N提高习题覆盖、降低KC Gini，质量全部通过预算。DED改善在N=10、15、20、25；其他N变差。因此它是较好的曝光研究候选，仍不是全N需求对齐成功。',
 'R2 Top-10：Ada 0.9239→0.9255，NOV 0.9805→0.9804，DED 0.4664→0.4456，习题覆盖25.22%→26.77%。',
 'R3的Ada与NOV全部N提高，但KC Gini全部N变差。R5 Top-10 Ada达到0.9296、NOV 0.9820，但覆盖只在Top-5提高，其他N下降，DED仅4/10个N改善。复杂图可以改善教育评分，却不会自动去偏。']),
 ('这些实验说明了什么',[
 '第一，更多关系不保证更好；单关系、组合关系与历史关系会产生相互作用。不能仅按是否加边判断模型优劣。',
 '第二，覆盖、均衡、个性化和需求对齐不是等价指标。Algebra覆盖增加仍可能伴随Ada超预算；Eedi覆盖改善同时DED变差。',
 '第三，Q派生边只是将已有高阶路径显式连接，没有增加新的观测信息。其收益可能来自路径缩短或传播方式；共享KC邻居也可能造成同类题目过度平滑。',
 '第四，历史边可直接带入平台原有练习分布。新增通道当前按家族归一化后求和，也可能改变消息尺度。这两点是待验证解释，现有结果没有证明它们就是下降原因。']),
 ('证据限制与下一步实施顺序',[
 '优先核查同图可重复性：Eedi R1/R3的图、配置（除组名）相同，抽样计数相同，却有不同训练损失和最终排名。deterministic=False，与GPU非确定性解释相符，但尚未排除其他运行/恢复因素。不能将其差异归因为不存在的KC边。',
 '随后先做无需重训的机制审计：统计每类边数量和节点度，记录归一化前后消息范数、相对初始语义的变化、同KC习题表示相似度，并分析曝光集中在哪些节点。',
 '基于审计再设计一次最小受控训练：固定完整图、层数和参数预算，比较当前通道求和与有尺度控制的通道融合；如历史通道明显占优，再单独测试历史消息强度。参数在训练侧或独立验证中确定。',
 '暂不继续添加边、加深网络或同时替换HGT。若后续换传播器，应在同图下单独比较CompGCN/HGT。保留统一图模式，不能根据三个测试集各自表现挑不同结构。',
 '验收仍逐N报告ΔAda≥−0.01、ΔNOV≥−0.03，配合DED/Gini/覆盖/列表差异以及学生级损失分布。单种子探索结果暂不作显著性与稳定性主张。'])]

def build_summary():
    # Explicit page groups keep the Chinese handout readable and independently shareable.
    story=[];html=[f'<!doctype html><meta charset="utf-8"><title>丰富教育图实验总结</title><style>{CSS}</style><main><header><h1>丰富教育图实验总结</h1><p>2026-11-17 | seed2024</p></header>']
    md=['# 丰富教育图实验总结（2026-11-17）','']
    for i,(title,paragraphs) in enumerate(SUMMARY):
        if i in (2,4):story.append(PageBreak())
        story += [para(title,H1 if i in (0,2,4) else H2)]
        html+=['<section><h2>'+title+'</h2>'];md+=['## '+title,'']
        for p in paragraphs:
            story.append(para(escape(p)));html+=['<p>'+escape(p)+'</p>'];md += [p,'']
        html+=['</section>']
    html+=['</main>']
    doc(OUT/'丰富教育图实验总结_20261117.pdf',story,False)
    (OUT/'丰富教育图实验总结_20261117.html').write_text('\n'.join(html),encoding='utf-8')
    (OUT/'丰富教育图实验总结_20261117.md').write_text('\n'.join(md),encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=True);models,sources=load()
    for ds in DATASETS:build_tables(ds,models[ds]);print(ds,flush=True)
    build_summary()
    write_json(OUT/'source_manifest.json',{'source_run':str(RUN.relative_to(ROOT)),'receipts':sources,'N':list(range(5,51,5)),'seed':2024,'precision':4,'Ep':False,'date':'2026-11-17'})
    print(OUT)

if __name__=='__main__':main()
