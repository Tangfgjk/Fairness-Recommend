"""Research update following the supplied November 9 summary, with new evidence."""
from pathlib import Path
from copy import deepcopy
from collections import Counter
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from write_two_round_graph_summary import ROOT,read_runs,font
from debias.io import read_json,write_json,sha256

REF=Path('C:/Users/21709/Desktop/科研20261109.docx')
OUT=ROOT/'runs/论文格式文档统计/两轮图改造实验总结_20261118'
DS=('Eedi','algebra2005','XES3G5M-sub-small')

def main():
    data,receipts=read_runs();audit={}
    for ds in DS:
        folder=ROOT/'runs/graph_causal_20261105'/ds/'audit/seed2024';r=read_json(folder/'complete.json')
        for name,h in r['outputs'].items():assert sha256(folder/name)==h
        receipts[str(folder.relative_to(ROOT))]=sha256(folder/'complete.json')
        audit[ds]={a:read_json(folder/a/'metrics.json') for a in ('A0','A1','A2','A3')}
    source_hash=sha256(REF)
    # Retain the supplied document's A4 geometry, theme and basic text/table styles.
    d=Document(REF)
    for child in list(d.element.body):
        if child.tag!=qn('w:sectPr'):d.element.body.remove(child)
    for border in list(d.styles.element.iter(qn('w:pBdr'))):border.getparent().remove(border)
    normal=d.styles['Normal'];normal.font.size=Pt(11);normal.font.name='Times New Roman'
    normal.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'宋体')
    normal.paragraph_format.line_spacing=1.25;normal.paragraph_format.space_after=Pt(7)
    for name,size in [('Title',19),('Heading 1',15),('Heading 2',12)]:
        s=d.styles[name];s.font.size=Pt(size);s.font.bold=True;s.font.color.rgb=RGBColor(0,0,0)
        s.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'黑体')
        s.paragraph_format.space_before=Pt(7);s.paragraph_format.space_after=Pt(7)
    sec=d.sections[0]
    sec.header.paragraphs[0].text='图改造与频次干预实验进展'
    sec.header.paragraphs[0].alignment=WD_ALIGN_PARAGRAPH.RIGHT
    for r in sec.header.paragraphs[0].runs:font(r,8)
    foot=sec.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.CENTER
    foot.text='2026年11月18日  |  ';f=OxmlElement('w:fldSimple');f.set(qn('w:instr'),'PAGE');foot._p.append(f)
    def p(t,bold=False):
        x=d.add_paragraph();font(x.add_run(t),11,bold);return x
    def h(t,new=False):
        x=d.add_paragraph(t,'Heading 1');x.paragraph_format.page_break_before=new
    def sub(t):d.add_paragraph(t,'Heading 2')
    def tab(head,rows,widths):
        t=d.add_table(rows=1,cols=len(head));t.autofit=False;t.alignment=WD_TABLE_ALIGNMENT.CENTER
        for col,w in zip(t.columns,widths):col.width=Inches(w)
        for i,vals in enumerate([head]+rows):
            cells=t.rows[0].cells if i==0 else t.add_row().cells
            for j,(c,v,w) in enumerate(zip(cells,vals,widths)):
                c.width=Inches(w);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                x=c.paragraphs[0];x.paragraph_format.space_after=Pt(0);x.paragraph_format.line_spacing=1.08
                x.alignment=WD_ALIGN_PARAGRAPH.LEFT if len(str(v))>26 else WD_ALIGN_PARAGRAPH.CENTER
                font(x.add_run(str(v)),9.5,i==0)
                pr=c._tc.get_or_add_tcPr();sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E8EDF2' if i==0 else ('F5F7F8' if i%2==0 else 'FFFFFF'));pr.append(sh)
                mar=OxmlElement('w:tcMar')
                for edge in ('top','left','bottom','right'):
                    e=OxmlElement('w:'+edge);e.set(qn('w:w'),'45' if edge in ('top','bottom') else '65');e.set(qn('w:type'),'dxa');mar.append(e)
                pr.append(mar)
            prop=t.rows[i]._tr.get_or_add_trPr();prop.append(OxmlElement('w:cantSplit'))
            if i==0:prop.append(OxmlElement('w:tblHeader'))
        gap=d.add_paragraph();gap.paragraph_format.space_after=Pt(0);gap.paragraph_format.space_before=Pt(0);gap.paragraph_format.line_spacing=Pt(3)
        font(gap.add_run(''),1)
    def results(run,arms):
        for ds in DS:
            sub(ds.replace('XES3G5M-sub-small','XES'))
            rows=[]
            for a in arms:
                v=data[run][ds][a]['top_n']['10']
                rows.append([a,f"{v['Ada']:.4f}",f"{v['KG4Ex-NOV-Set']:.4f}",f"{v['DED']:.4f}",f"{v['ItemCoverage']*100:.2f}%",f"{v['ListJaccardDistance']:.4f}"])
            tab(['模型','Ada ↑','NOV ↑','DED ↓','习题覆盖 ↑','列表距离 ↑'],rows,[.50,.85,.85,.85,1.02,1.00])
    d.add_paragraph('图改造与频次干预实验进展总结','Title')
    p('在2026年11月9日总结基础上补充结果并纳入丰富图实验',True)
    p('两轮均在Eedi、Algebra2005和XES上使用seed 2024。第一轮含4组固定模型传播诊断与6组训练；第二轮含6组丰富图对照。训练组均使用25轮最终模型。')
    p('目前结论：传播方式和部分教育关系有价值，但效果依赖数据集与推荐长度。覆盖或差异提升可以伴随轻微质量损失；同时，图更复杂、覆盖更广并不自动意味着需求曝光更合理或频次偏好已消除。',True)
    sub('第一部分 传播诊断')
    tab(['组别','保留或关闭的信息'],[['A0','掌握和遗忘消息均保留'],['A1','保留遗忘 关闭掌握'],['A2','保留掌握 关闭遗忘'],['A3','关闭邻居消息 保留自环等变换']],[.55,5.22])
    p('A组冻结同一C0-B checkpoint，仅在推断时屏蔽消息；原图度数和归一化系数保持不变，不重新训练。')
    sub('第二与第三部分 改图和频次干预')
    tab(['组别','设置'],[['G0','一层CompGCN 掌握与遗忘 rec等权正例采样'],['G1','掌握和遗忘分家族归一化后聚合'],['G2','G1基础上采用两层传播 无Q覆盖边'],['G3','G2基础上加入习题与知识点Q覆盖边'],['F0','G0加频次校正采样'],['F1','预先固定G3加同样频次校正采样']],[.55,5.22])
    h('传播诊断得到的结果',True)
    p('冻结模型屏蔽消息，可以检查已训练模型依赖什么；它不等同于重新训练一个没有该关系的模型，不能将所有退化都解释为该关系的独立训练贡献。')
    rows=[]
    for ds in DS:
        for a in ('A0','A3'):
            v=audit[ds][a]['top_n']['10'];rows.append([ds.replace('XES3G5M-sub-small','XES'),a,f"{v['Ada']:.4f}",f"{v['DED']:.4f}",f"{v['ItemCoverage']*100:.2f}%",f"{v['ListJaccardDistance']:.4f}"])
    tab(['数据集','组别','Ada ↑','DED ↓','覆盖 ↑','列表距离 ↑'],rows,[1.0,.5,.8,.8,1.0,.97])
    sub('邻居消息确实影响个性化与曝光')
    p('Top-10关闭全部邻居后，Eedi覆盖从52.53%降至5.17%，XES从24.10%降至3.24%；两者DED分别从0.4573增至0.9534、从0.4772增至0.9012。Algebra2005覆盖从9.87%降至1.57%，Ada从0.7152降至0.6269。说明原模型确实使用了图消息。')
    sub('掌握与遗忘的作用并不相同')
    p('Eedi关闭遗忘的A2虽然Ada只下降0.0023，但DED增至0.8547、覆盖降至12.03%。XES关闭掌握的A1使Ada从0.9267降至0.8798，关闭遗忘的A2也使DED增至0.6660。仅看Ada会漏掉曝光和个性化的损失。')
    p('Algebra2005关闭遗忘后，Ada反而从0.7152升至0.7506，但DED升至0.6049、列表距离从0.8346降至0.6657；关闭掌握后DED降低到0.3451，但Ada降至0.6786。这不是简单的某一关系完全无用，而是不同目标发生取舍。')
    p('A0使用旧模型最佳checkpoint，G0使用新训练第25轮，因此A0和G0不能混为同一基线。')
    h('第一轮训练实验的代表性结果',True)
    p('下表统一取Top-10，NOV为KG4Ex-NOV-Set；覆盖是全题库获得曝光的比例，列表距离为学生间题集Jaccard距离。↑越高越好，↓越低越好。')
    results('graph_causal_20261105',('G0','G1','G2','G3','F0','F1'))
    h('第一轮实验的整体解释',True)
    sub('Eedi 分通道传播有用 频次校正依赖基础图')
    p('G1相对G0在全部N提高Ada并降低DED。G2相对G1在全部N降低习题Gini、提高习题覆盖和列表距离，DED在9/10改善，Ada略有下降。Top-10 G2相对G0：Ada 0.7033→0.7090，NOV 0.9697→0.9667，DED 0.4068→0.3556，覆盖50.53%→54.96%。')
    p('G3相对G2加入Q边后，覆盖和列表距离在全部N下降。F1相对G3又在全部N提高覆盖与列表距离、9/10降低DED，但Ada全部N下降。因此频次校正不是无条件有效，需要明确比较对象。')
    sub('Algebra2005 有曝光收益 也存在质量超预算')
    p('G1、G2相对G0的Ada@5分别下降约0.0111、0.0137，其他N满足质量预算。Top-10 G2的Ada下降0.0083、NOV下降0.0022，习题覆盖7.29%→8.12%，KC覆盖22.32%→33.04%；但DED从0.4444升至0.4625，属于覆盖收益与需求对齐损失并存。')
    p('G3相对G0的Ada在全部N超过0.01下降预算。F1相对G3恢复了Ada，但相对G0仍在N=5、10、15超预算。不能只用F1相对较弱G3的恢复，宣称其已优于基础模型。')
    sub('XES Q覆盖有收益 频次校正没有继续改善需求对齐')
    p('G3相对G2在全部N提高Ada、降低习题Gini并增大列表距离，DED改善9/10。F1相对G3则在全部N降低Ada、提高DED与习题Gini、降低覆盖。F0相对G0的习题Gini全部N降低，但DED仅1/10改善。')
    p('第一轮各训练组相对本轮G0：Eedi与XES全部N通过质量预算；Algebra除上述位置外通过。所有NOV均满足绝对下降不超过0.03。')
    sub('频次干预的实际含义')
    p('采样只在同一训练学生、相同KC集合、相近难度与教育距离分组内调整rec正例概率，低rec频次题权重相对更高。保留分组正例预算和原负采样；这干预的是教育伪标签频次，不是已经识别的因果从众效应。')
    h('本次丰富图实验与结果',True)
    p('本次复用现有能力、难度、区分度和语义输入，在两层基础图上增加关联关系。三个数据集采用统一构图规则。')
    tab(['组别','设置'],[['R0','掌握 遗忘 Q覆盖基础图'],['R1','R0加共享知识点习题关联'],['R2','R0加共同出题知识点共现'],['R3','R0加两类Q派生关系'],['R4','R0加曾答对 曾答错历史边'],['R5','R0加全部上述关系']],[.55,5.22])
    p('Q派生边按正Jaccard相似度选每节点最多10个邻居，再作无向并集；传播按普通关系边处理。历史按学生 习题 结果去重，暂不使用次数和时间。Eedi每题只对应一个KC，因此R2无新增边，校验后复用R0；共18个逻辑结果，实际17次训练。')
    sub('Eedi Top 10')
    # One overview table here avoids splitting the three full tables onto a short continuation.
    rows=[]
    for ds in DS:
        for a in ('R0','R5'):
            v=data['rich_graph_seed2024_20261113'][ds][a]['top_n']['10'];rows.append([ds.replace('XES3G5M-sub-small','XES'),a,f"{v['Ada']:.4f}",f"{v['KG4Ex-NOV-Set']:.4f}",f"{v['DED']:.4f}",f"{v['ItemCoverage']*100:.2f}%"])
    d.paragraphs[-1].text='三个数据集基础图与完整图的Top 10对照'
    tab(['数据集','模型','Ada ↑','NOV ↑','DED ↓','覆盖 ↑'],rows,[1,.5,.8,.8,.8,1.17])
    p('完整R5在Eedi和Algebra的Top-10覆盖提高，但DED变差；在XES提升Ada与NOV、降低DED，但覆盖没有提高。不同收益不能合并为一个“全面更好”的结论。')
    h('本次各扩展模型的Top 10结果',True)
    results('rich_graph_seed2024_20261113',tuple(f'R{i}' for i in range(6)))
    p('上表保留各组实际数值，以下讨论结合全部N。R0与旧G3的辅助关系参数表和初始化安排不同，因此跨轮数值只作参照，模块贡献优先使用本轮内部对照。')
    h('本次结果说明了什么',True)
    sub('Eedi 有局部差异收益 需求对齐没有改善')
    p('R5的Ada与NOV全部N通过预算，不同题集比例9/10提高；但DED全部N变差。覆盖只在N=5、10、15提高，N≥20下降。R4单加历史边也使DED全部N变差。因而目前只能支持局部多样性收益。')
    sub('Algebra2005 轻量习题关联比全部关系更值得研究')
    p('R1在N=15至50的DED、习题覆盖和列表距离全部改善，质量全部N通过；但Top-5/10更集中，Top-10列表距离0.7956→0.7155。R5虽在全部N提高习题与KC覆盖，但N=25至50的Ada下降超过0.01，最大0.0126。R4在N=5、25、30、35、40也超预算。')
    sub('XES 知识点共现有曝光收益 完整组合主要改善评分')
    p('R2在全部N提高习题覆盖、降低KC Gini；DED在N=10、15、20、25改善，质量全N通过。R3的Ada与NOV全部N提高，但KC Gini全部N变差。R5的覆盖仅Top-5提高，其他N下降，尚不能确定完整图更适合去偏目标。')
    sub('CFP显示覆盖改善不等于频次偏好消失')
    rows=[]
    for ds in DS:
        m=data['rich_graph_seed2024_20261113'][ds]
        rows.append([ds.replace('XES3G5M-sub-small','XES')]+[f"{m[a][k]['value']:.4f}" for a,k in [('R0','CFP'),('R5','CFP'),('R0','strict_CFP'),('R5','strict_CFP')]])
    tab(['数据集','R0 CFP','R5 CFP','R0严格CFP','R5严格CFP'],rows,[1.0,1.05,1.05,1.33,1.34])
    p('CFP衡量匹配题对中高rec频次题分数更高的学生平均比例，接近0.5表示单向偏好较弱。严格子集要求KC集合相同、难度和区分度差距均不超过0.1。R5严格CFP在Eedi和XES升高，Algebra虽略降仍接近1，不能说全部频次偏好已被消除。')
    p('严格子集仅覆盖Eedi 24人、Algebra 49人、XES 36人；不能把其结果外推到所有学生或所有推荐槽位。')
    h('综合结论与下一步',True)
    p('两轮共同说明：传播消息确实影响模型，但更多关系并不保证更好的教育适配与曝光分配。图结构增强属于表示改进；需要需求条件下的频次和曝光证据，才能支持相应去偏解释。',True)
    p('仍允许Ada和NOV小幅下降：逐N以Ada绝对下降不超过0.01、NOV不超过0.03为参考。覆盖、Gini、推荐差异不要求全部同时提升，但核心目标和主要比较对象应在新实验前确定。')
    sub('先解决解释可信度')
    p('Eedi R1和R3实际图、配置及检查的采样计数相同，结果却不同。配置关闭确定性计算，GPU数值波动是可能原因，但尚未排除续跑等运行因素。应先核查初始化、恢复路径与确定性，不能把同图差异归因于不存在的KC共现边。')
    sub('再检查消息传播机制')
    p('利用现有checkpoint统计各关系边数、节点度、归一化后消息范数、表示相对初始语义的变化、同KC习题相似度及曝光集中节点。新增Q边可能重复强化已有路径，大量历史边可能影响消息尺度；这两点目前是待验证假设，不是已经定位的原因。')
    sub('最后进行一次最小受控改进')
    p('固定图与训练协议，对比当前通道求和和有尺度控制的通道融合；如审计显示历史通道过强，再单独测试其强度。参数在训练侧或独立验证中确定。暂不同时增加关系、加深网络和更换HGT。')
    p('保留Eedi传播组织、Algebra习题关联、XES的Q覆盖与KC共现作为研究线索，但最终维持三个数据集统一方法，不根据各测试集结果分别选择结构。')
    sub('来源与范围')
    p('本报告参考《科研20261109.docx》的传播诊断 改图实验 频次干预结构，新增丰富图实验及更多Top-10实际结果。原始指标来自runs/graph_causal_20261105与runs/rich_graph_seed2024_20261113；按完成记录逐文件校验哈希。训练组均为单种子探索性结果，不作显著性与稳定性结论。')
    OUT.mkdir(parents=True,exist_ok=True);target=OUT/'科研进展总结_图传播频次干预与丰富图实验_20261118.docx';d.save(target)
    assert sha256(REF)==source_hash
    write_json(OUT/'research_update_sources.json',{'reference_docx':str(REF),'reference_sha256':source_hash,'runs':receipts,'representative_N':10,'all_N_trends':list(range(5,51,5))})
    print(target)

if __name__=='__main__':main()
