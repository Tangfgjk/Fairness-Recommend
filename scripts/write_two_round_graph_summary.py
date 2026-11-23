"""Evidence-backed Word summary of graph-causal and rich-graph experiments."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from debias.io import read_json,write_json,sha256
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT

OUT=ROOT/'runs/论文格式文档统计/两轮图改造实验总结_20261118'
DS=('Eedi','algebra2005','XES3G5M-sub-small')
KEYS=('Ada','KG4Ex-NOV-Set','DED','ItemCoverage')

def read_runs():
    data={};receipts={}
    for run,arms in [('graph_causal_20261105',('G0','G1','G2','G3','F0','F1')),('rich_graph_seed2024_20261113',tuple(f'R{i}' for i in range(6)))]:
        data[run]={}
        for ds in DS:
            data[run][ds]={};context=set()
            for arm in arms:
                folder=ROOT/'runs'/run/ds/arm/'seed2024';r=read_json(folder/'complete.json')
                for name,h in r['outputs'].items():
                    if sha256(folder/name)!=h:raise ValueError('Changed output '+str(folder/name))
                m=read_json(folder/'metrics.json');context.add(m['context_hash']);data[run][ds][arm]=m
                receipts[str(folder.relative_to(ROOT))]=sha256(folder/'complete.json')
            assert len(context)==1
    return data,receipts

def font(run,size=11,bold=False):
    run.font.name='Times New Roman';run.font.size=Pt(size);run.bold=bold
    run._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'宋体')

def build(data):
    d=Document();s=d.sections[0]
    for border in list(d.styles.element.iter(qn('w:pBdr'))):
        border.getparent().remove(border)
    s.page_width=Inches(8.5);s.page_height=Inches(11)
    s.top_margin=s.bottom_margin=Inches(.72);s.left_margin=s.right_margin=Inches(.78)
    s.header_distance=s.footer_distance=Inches(.3)
    normal=d.styles['Normal'];normal.font.name='Times New Roman';normal.font.size=Pt(11)
    normal.element.rPr.rFonts.set(qn('w:eastAsia'),'宋体')
    normal.paragraph_format.line_spacing=1.3;normal.paragraph_format.space_after=Pt(7)
    for name,size in [('Title',20),('Heading 1',15),('Heading 2',12)]:
        st=d.styles[name];st.font.name='Times New Roman';st.font.size=Pt(size);st.font.bold=True;st.font.color.rgb=RGBColor(0,0,0)
        st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'黑体')
        st.paragraph_format.space_before=Pt(10);st.paragraph_format.space_after=Pt(7)
    p=s.header.paragraphs[0];p.text='两轮图改造实验结果分析';font(p.runs[0],9);p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    p=s.footer.paragraphs[0];p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    r=p.add_run('2026年11月18日  |  ');font(r,9)
    f=OxmlElement('w:fldSimple');f.set(qn('w:instr'),'PAGE');p._p.append(f)
    def para(t,bold=False):
        p=d.add_paragraph();r=p.add_run(t);font(r,bold=bold);return p
    def heading(t,new=False):
        p=d.add_paragraph(t,'Heading 1');p.paragraph_format.page_break_before=new;return p
    def sub(t):d.add_paragraph(t,'Heading 2')
    def table(headers,rows,widths):
        t=d.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
        for c,w in zip(t.columns,widths):c.width=Inches(w)
        for ri,vals in enumerate([headers]+rows):
            cells=t.rows[0].cells if ri==0 else t.add_row().cells
            for j,(cell,value,w) in enumerate(zip(cells,vals,widths)):
                cell.width=Inches(w);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1.15
                p.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 or len(str(value))>24 else WD_ALIGN_PARAGRAPH.CENTER
                r=p.add_run(str(value));font(r,10,ri==0)
                pr=cell._tc.get_or_add_tcPr()
                sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E5EBF0' if ri==0 else ('F5F7F9' if ri%2==0 else 'FFFFFF'));pr.append(sh)
                margins=OxmlElement('w:tcMar')
                for edge in ['top','left','bottom','right']:
                    e=OxmlElement('w:'+edge);e.set(qn('w:w'),'85');e.set(qn('w:type'),'dxa');margins.append(e)
                pr.append(margins)
            trpr=t.rows[ri]._tr.get_or_add_trPr();no=OxmlElement('w:cantSplit');trpr.append(no)
            if ri==0:
                repeat=OxmlElement('w:tblHeader');trpr.append(repeat)
        d.add_paragraph().paragraph_format.space_after=Pt(1)
    def deltas(run,comparisons):
        rows=[]
        for ds,a,b in comparisons:
            m=data[run][ds];v=m[a]['top_n']['10'];ref=m[b]['top_n']['10']
            rows.append([ds.replace('XES3G5M-sub-small','XES'),a+' − '+b]+[f'{v[k]-ref[k]:+.4f}' for k in KEYS[:3]]+[f'{100*(v[KEYS[3]]-ref[KEYS[3]]):+.2f}'])
        table(['数据集','对比','ΔAda','ΔNOV','ΔDED','Δ覆盖\n百分点'],rows,[1.02,.93,.83,.83,.83,1.50])
    d.add_paragraph('两轮图改造实验结果分析','Title')
    para('图传播与频次校正实验 及 丰富教育图实验',True)
    para('本报告汇总三个数据集、seed 2024的两轮实验，用代表性Top-10对照和Top-5至50整体趋势，判断图复杂化是否值得继续，以及新增关系是否具有去偏价值。')
    para('主要结论：增加图层或关系没有带来跨数据集一致收益。部分结构有条件地改善教育质量、覆盖或推荐差异，但完整组合不是普遍最优。频次校正与历史关系也不能直接视为有效去偏。',True)
    sub('两轮实验分别改了什么')
    table(['第一轮','设置'],[
        ['G0','原一层CompGCN；rec正例等权采样'],['G1','掌握与遗忘按关系家族归一化后融合'],['G2','分通道两层传播；无Q覆盖边'],['G3','与G2同深度；加入习题与知识点的Q覆盖边'],['F0','G0加频次校正采样'],['F1','预先固定G3加频次校正采样']],[.65,6.09])
    table(['第二轮','设置'],[
        ['R0','两层掌握 遗忘 Q覆盖基础图'],['R1','R0加共享知识点的习题关联'],['R2','R0加共同出题的知识点共现'],['R3','R0加两类Q派生关联'],['R4','R0加学生曾答对 曾答错历史边'],['R5','R0加全部上述关系']],[.65,6.09])
    heading('第一轮实验结果',True)
    para('第一轮改变传播方式、深度、Q覆盖关系和rec正例采样。频次校正在教育条件分组内提高低rec频次题的正例抽样概率，保留学生与分组的样本预算；它干预的是训练伪标签频次，不等于按真实历史热度直接降分。')
    sub('代表性Top 10变化')
    deltas('graph_causal_20261105',[(ds,a,b) for ds in DS for a,b in [('G3','G2'),('F1','G3')]])
    para('Δ为前一模型减后一模型；Ada和NOV越高越好，DED越低越好；覆盖变化单位为百分点。这里只展示代表性位置，以下结论检查了全部10个N。')
    sub('Eedi 传播组织有用 加边与去偏采样有取舍')
    para('G1相对G0在全部N提高Ada并降低DED。G2相对G1在全部N降低习题Gini、提高覆盖和列表距离，DED在9/10个N降低，但Ada略有下降。加入Q覆盖边后，G3相对G2在全部N降低覆盖和列表距离，DED仅1/10改善。F1相对G3能恢复部分曝光与差异：全部N提高覆盖和列表距离、9/10降低DED，同时Ada全部N下降。')
    sub('Algebra2005 增加Q关系后的教育质量损失较大')
    para('G3相对G2的Ada在全部N下降，Top-10下降0.0171。虽然部分曝光均衡和推荐差异改善，不能忽略教育质量代价。F1相对G3在全部N恢复Ada，但DED仅3/10改善；频次校正能改变优化结果，尚不能据此认定需求曝光得到改善。')
    sub('XES Q覆盖关系有价值 频次校正并未继续带来收益')
    para('G3相对G2在全部N提高Ada、降低习题Gini并增大列表距离，DED在9/10改善，覆盖在9/10提高。F1相对G3则在全部N降低Ada、提高DED与习题Gini、降低覆盖。因此，同一采样策略在不同数据或主干上可能互补，也可能相互抵消。')
    heading('第二轮实验结果',True)
    para('第二轮沿用现有能力、难度、区分度和语义输入，只扩展传播关系。习题关联与知识点共现来自Q矩阵；以正Jaccard相似度选取每节点最多10个邻居并作无向并集。历史边按学生 习题 结果去重，不编码次数或时间。')
    sub('代表性Top 10变化')
    deltas('rich_graph_seed2024_20261113',[(ds,'R5','R0') for ds in DS]+[('algebra2005','R1','R0'),('XES3G5M-sub-small','R2','R0')])
    sub('Eedi 完整图的差异收益没有转化为需求对齐')
    para('R5的Ada与NOV全部N在预算内，不同题集比例在9/10提高。但DED在全部N变差；覆盖只在N=5、10、15提高，N≥20下降。单独加入历史边的R4也使DED全部N变差。可支持局部多样性收益，不能支持需求曝光去偏成功。')
    sub('Algebra2005 习题关联更值得研究 历史边有质量代价')
    para('R1在N=15至50的DED、习题覆盖和列表距离全部改善，Ada与NOV全部N通过预算；但Top-5/10更集中，Top-10列表距离从0.7956降至0.7155。R5的习题与KC覆盖全部N提高，但N=25至50的Ada损失超过0.01，最大0.0126。覆盖增加与质量受损同时存在。')
    sub('XES 知识点共现有曝光收益 完整组合偏向教育评分')
    para('R2在全部N提高习题覆盖、降低KC Gini，质量均在预算内；DED改善集中于N=10、15、20、25。R3的Ada与NOV全部N提高，但KC Gini全部N变差。R5 Top-10的Ada提升0.0056，但习题覆盖仅Top-5改善，其他N下降；不能据其较高Ada选择为统一去偏模型。')
    heading('两轮结果共同说明的问题',True)
    sub('教育质量 曝光分配与推荐差异需要分别评价')
    para('两轮都出现适配性提高却曝光更集中的情况，也出现覆盖改善却DED变差的情况。Ada衡量掌握度接近目标，NOV衡量推荐知识点集合相对答对历史的新颖性；DED参照包含掌握与遗忘的原教育规则。它们优化的对象不同。当前结果支持研究质量可控的曝光调整，尚不支持已实现广义公平或消除全部频次偏好。')
    sub('质量预算主要暴露在Algebra2005')
    table(['轮次与基线','Ada下降超过0.01的位置','NOV预算'],[
        ['第一轮 相对G0','Algebra：G1/G2/F0在N=5；G3全部N；F1在N=5、10、15。Eedi和XES全部通过。','所有组\n全部通过'],
        ['第二轮 相对R0','Algebra：R4在N=5、25、30、35、40；R5在N=25至50。其余组以及Eedi和XES通过。','所有组\n全部通过']],[1.30,4.39,1.05])
    para('预算为Ada绝对下降不超过0.01、KG4Ex-NOV-Set绝对下降不超过0.03；不通过位置保留为取舍信息，不改写为达标。这些阈值是结果验收参考，并非模型训练中的硬约束。')
    sub('两轮基线和同图运行差异限制了归因')
    para('两轮均为单种子2024、25轮最终模型、原完整三元组监督；各数据集测试学生分别为Eedi 234人、Algebra2005 144人、XES 241人。第二轮R0与旧G3的关系参数表及初始化安排不同，因此不应把跨轮差异全部归因于新增关系。正式贡献优先用各轮内部对照。')
    para('Eedi每题仅一个KC，知识点共现边为空，R2复用R0。R1和R3的实际图、配置与检查的采样计数相同，却得到不同结果。deterministic=False使GPU数值非确定性成为可能解释，但尚未排除恢复或其他运行因素。这个差异不能归因于不存在的KC边，也提示小幅提升尚不足以证明稳定收益。')
    heading('下一步研究建议',True)
    sub('先核查可重复性与传播机制')
    para('第一步检查Eedi同图R1/R3的初始化、训练路径、续跑记录与数值确定性。先定位同图不同结果的来源，再解释量级相近的模块提升；本阶段无需立即扩展多随机种子。')
    para('第二步在保存的模型上做机制审计：记录各关系的边数、节点度、归一化后消息范数、更新量相对原始语义的比例；比较同KC题目表示相似度与最终曝光。重点判断新增Q路径是否重复强化同类题目，历史通道是否因边多或消息尺度大而主导传播。这些目前是待检验假设。')
    sub('再开展一次最小受控改进')
    para('固定图、层数和训练设置，比较当前关系通道求和与有尺度控制的通道融合；若审计发现历史通道过强，再单独调整其强度。保持训练侧或独立验证选参，不根据测试集分别挑结构。若要比较HGT，放到同一图上的独立传播器对照中。')
    para('保留的研究线索是：Eedi的传播组织、Algebra2005的习题关联、XES的Q覆盖与知识点共现。这些线索用于设计统一机制，不作为给每个数据集定制图结构的依据。当前暂不追加更多关系、时序模块或更深网络。')
    sub('后续实验的验收依据')
    para('逐N检查Ada和NOV预算，并完整报告DED、习题与KC Gini、覆盖率、不同题集比例、列表距离及学生级质量损失。核心目标以需求曝光对齐为主，覆盖与个性化作为辅助证据；只提升Ada属于表示收益，不能独自作为去偏结论。')
    sub('数据来源与复核说明')
    para('原始结果位于本项目runs下的graph_causal_20261105和rich_graph_seed2024_20261113目录。报告构建时校验各完成记录中的文件哈希，代表性数值直接从metrics.json提取；完整N结果仍保留在原论文格式统计文档。第一轮A0至A3固定checkpoint屏蔽诊断不在本次主要汇总范围内。')
    OUT.mkdir(parents=True,exist_ok=True)
    target=OUT/'两轮图改造实验总结与后续建议_20261118.docx';d.save(target);return target

if __name__=='__main__':
    data,receipts=read_runs();target=build(data)
    write_json(OUT/'source_manifest.json',{'receipt_sha256':receipts,'date':'2026-11-18','representative_N':10,'full_trend_N':list(range(5,51,5))})
    print(target)
