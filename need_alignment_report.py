"""Self-contained continuation of the project's local paper-report format."""
import base64
import csv
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from debias.io import ROOT, read_json, write_json, sha256

LABELS = {
    'Ada': ('Ada ↑', True), 'KG4Ex-NOV-Set': ('KG4Ex-NOV-Set ↑', True),
    'JSD_need': ('个人需求 JSD ↓', False), 'KC_JSD_population': ('群体知识点 JSD ↓', False),
    'KC_TV_population': ('群体知识点 TV ↓', False),
    'ItemGini': ('ItemGini ↓', False), 'KCGini': ('KCGini ↓', False),
    'ItemCoverage': ('ItemCoverage', True), 'KCCoverage': ('KCCoverage', True),
    'DED': ('DED（习题 TV）↓', False), 'Item_rule_overlap': ('规则 Top-N 习题交集 ↑', True),
    'Item_in_rule_top50': ('落在规则 Top-50 内 ↑', True),
    'KC_rule_recovery': ('规则知识点找回比例 ↑', True),
    'distance_regret': ('原公式距离差 ↓', False),
}
CSS = '''body{margin:0;background:#eff3f7;color:#183247;font:15px/1.75 "Microsoft YaHei",Arial,sans-serif}main{max-width:1500px;margin:24px auto;background:white;padding:32px 38px}h1{font-size:30px;line-height:1.4}h2{margin-top:38px;border-bottom:2px solid #294c71;padding-bottom:8px}h3{margin-top:24px}p{max-width:1150px}.muted{color:#536979;font-size:13px}.note{border-left:4px solid #bc8021;background:#fff8e9;padding:12px 16px}.controls{display:flex;gap:18px;flex-wrap:wrap;align-items:center;background:#f1f6fa;padding:14px;margin:16px 0}select{font:inherit;padding:5px 8px;max-width:100%}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}th,td{padding:7px 10px;border-bottom:1px solid #dfe5eb;text-align:right;white-space:nowrap}th{background:#f0f5fa}th:first-child,td:first-child{text-align:left}.rule{background:#edf4ff}.warning{color:#955d0d}summary{cursor:pointer;font-weight:bold}details{margin:18px 0}img{width:100%;height:auto}.grid3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}.grid3 article{border:1px solid #dce4eb;padding:10px}svg{width:100%;height:auto;display:block}a{color:#155c9b}code{overflow-wrap:anywhere}caption{text-align:left;padding:8px 0}button{font:inherit;padding:6px 12px;cursor:pointer}@media(max-width:850px){main{margin:0;padding:16px}.grid3{grid-template-columns:1fr}h1{font-size:24px}}'''


def table(head, rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+escape(str(x))+'</th>' for x in head)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def data_link(path, title):
    return '<a download="'+escape(path.name)+'" href="data:text/csv;base64,'+base64.b64encode(path.read_bytes()).decode()+'">'+escape(title)+'</a>'


def render(out):
    data = read_json(out/'report_data.json')
    paper = ROOT/'runs/论文格式文档统计'/out.name
    paper.mkdir(parents=True, exist_ok=True)
    intro = []
    for ds, d in data['datasets'].items():
        selected = {r['model']: r for r in d['summaries'] if r['N']==10}
        eligible = [r for r in selected.values() if r['model']!='Rule']
        best = min(eligible, key=lambda x:x['JSD_need'])
        e0, trans = selected['E0'], selected['TransE']
        intro.append(f'<li><strong>{escape(ds)}</strong>：Top-10个人需求JSD，E0为{e0["JSD_need"]:.4f}，'
                     f'TransE为{trans["JSD_need"]:.4f}；本次比较最低的是{escape(best["model"])}（{best["JSD_need"]:.4f}）。'
                     '这是与原人工规则的一致程度，不是实际学习收益排名。</li>')
    p = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
         '<title>规则需求与推荐结果：原始对比模型及后续改造</title><style>'+CSS+'</style></head><body><main>',
         '<h1>原始对比模型与后续改造，推荐到了学生需要的知识点吗？</h1>',
         '<p class="muted">2026-11-30 · 三数据集 · seed2024 · 冻结分数复算 · 原有实验文件保持不变</p>',
         '<h2>主要结果</h2><ul>'+''.join(intro)+'</ul>',
         '<p class="note"><strong>蓝色是原人工公式下的最优参照。</strong>对每名测试学生，计算习题掌握度乘积 M、知识点平均遗忘度 F，'
         '按 d=√[(0.8−M)²+(0.8−F)²] 从小到大选 Top-N，再映射到知识点。它不是“每个知识点都达到0.8”，也不是实际学习收益的绝对最优。'
         '候选题库不一定存在 M=F=0.8 的题。蓝色需求分布通常也不均匀。</p>',
         '<div class="controls"><label>数据集 <select id="ds"></select></label><label>图示推荐长度 <select id="n"><option>10</option><option>50</option></select></label>'
         '<label>绿色对比模型 <select id="method"></select></label></div>',
         '<h2>1. 个人匹配与群体匹配分开看</h2>',
         '<p>个人JSD先逐学生计算再平均；群体JSD先汇总全体学生份额再计算。两者都越低越贴近同一规则需求，但不能互相替代。'
         '例如两名学生分别需要A、B，却互相推荐错了：群体比例可以完全正确，个人仍然完全错配。这里不是原论文的H/M/T流行度UPD。</p>',
         '<div id="results"></div>',
         '<p class="muted">最优加粗、次优下划线；Rule不参与。覆盖率只描述覆盖范围，不作“越高必然越好”的最优标记。'
         '群体知识点TV和DED不是同一指标：DED是习题维度的曝光TV。蓝色Rule的需求JSD、TV、距离差为0是定义结果。</p>',
         '<h2>2. 群体知识点份额：偏向了哪些知识点？</h2>',
         '<p>同一知识点在三种分布中位置完全一致。下面展示三者份额并集最高的15个知识点，其余合并为“其他”；所有距离仍在完整知识点空间计算。</p>',
         '<div id="popChart"></div><div id="popTable"></div>',
         '<h2>3. 个人知识点图：蓝色规则、红色E0、绿色对比模型</h2>',
         '<p>每一格固定对应一个知识点，三张图的格点位置一致，圆面积表示推荐份额。灰点表示该列表没有分配到该知识点。'
         '<strong>坐标只是知识点编号，不表示语义远近或先修距离；不能用图上两点的欧氏距离判断教育差距。</strong></p>',
         '<div class="controls"><label>示例学生 <select id="case"></select></label></div><div id="caseInfo"></div><div id="caseGrid" class="grid3"></div>',
         '<div id="caseTable"></div>',
         '<p class="muted">示例按E0在Top-10的原公式平均距离差排序，固定选择P10、P50、P90附近学生，不按改进模型的收益挑选。'
         '这些是事后说明案例，整体结论使用全部测试学生。</p>',
         '<h2>4. 原公式找回情况与教育质量取舍</h2><div id="fidelity"></div>',
         '<p>原公式距离差是“模型平均距离−规则最优平均距离”，越低越接近原标签构造目标。Ada仅关注掌握度适配，NOV关注相对答对历史知识点的新颖性；'
         '它们与联合距离、需求JSD不是同一个目标。质量参考预算仍为逐N Ada下降不超过0.01、NOV下降不超过0.03，超出位置照实保留。</p>',
         '<h2>5. 逐N论文表格</h2><p>以下包含Top-5至Top-50全部结果。单种子不报告跨种子标准差，不把学生差异当作种子方差。</p>']
    for ds, d in data['datasets'].items():
        p.append('<details><summary>'+escape(ds)+'：每个指标一张表</summary>')
        lookup = {(r['model'],r['N']):r for r in d['summaries']}
        for key, (label, high) in LABELS.items():
            rows = []
            for n in range(5,51,5):
                values = sorted(set(lookup[m,n][key] for m in data['models'] if m!='Rule'), reverse=high)
                cells = []
                for m in data['models']:
                    value = lookup[m,n][key]; text=f'{value:.4f}'
                    if m!='Rule' and key not in ('ItemCoverage','KCCoverage'):
                        if np.isclose(value,values[0],atol=1e-12,rtol=0):text='<b>'+text+'</b>'
                        elif len(values)>1 and np.isclose(value,values[1],atol=1e-12,rtol=0):text='<u>'+text+'</u>'
                    cells.append(text)
                rows.append([n,*cells])
            p.append('<h3>'+label+'</h3>'+table(['N',*data['models']],rows))
        p.append('</details>')
    p.append('<h2>6. 分数并列审计与解释边界</h2><div id="ties"></div>')
    p.append('<p>排序统一使用原分数降序、完全并列时按习题编号升序。恒分或边界并列较多的模型，其具体Top-N受到并列规则影响，'
             '不能把这种排序完全解释为模型学到的内容偏好。本次没有通过随机抖动制造差异。</p>')
    p.append('<p>本报告验证的是相对于人工需求参照的推荐匹配与分配偏离。非均匀推荐本身不构成流行度偏差证据；也没有据此识别因果影响、真实曝光机会缺失或实际学习收益。'
             '当前尚未加入先修图距离，避免把Q共现当作先修关系。历史/错误JSD作为不同含义的补充参照保留在CSV中。</p>')
    p.append('<details><summary>数据、公式、模型与复现来源</summary><p>原始对比模型取历史存档seed2024；后续模型取已完成、带哈希回执的正式分数。'
             '核验测试UID、候选数、Q矩阵、实体/关系字典、训练三元组、测试状态三元组、规则距离和原始历史。'
             '每题对k个知识点分配1/k单位曝光；同一N、同一群体、同一规则参照。Ada继承原测试mlkc两位小数；规则距离使用完整精度状态。'
             '历史指标不直接抄用，全部从排序统一复算。没有训练、加载checkpoint或神经推断。</p>')
    p.append(table(['模型','含义'],[[escape(m),escape(data['descriptions'].get(m,m))] for m in data['models']]))
    p.append('<p>'+data_link(out/'all_models_all_N.csv','下载全部模型全部N统计CSV')+' ｜ '+data_link(out/'model_inventory.csv','下载模型来源清单')+' ｜ '+
             data_link(out/'data_mapping_checks.csv','下载数据一致性核验')+'</p></details>')
    p.append('<script id="data" type="application/json">'+json.dumps(data, ensure_ascii=False, allow_nan=False).replace('<','\\u003c')+'</script>')
    p.append('<script>'+JS+'</script></main></body></html>')
    target=paper/'统计结果.html';target.write_text(''.join(p),encoding='utf-8')
    # Reusable standalone research figures, matching the report's reviewed numbers.
    for ds,d in data['datasets'].items():
        fig,axes=plt.subplots(1,2,figsize=(15,5.5),sharey=True)
        models=[m for m in data['models'] if m!='Rule']
        for ax,key,title in zip(axes,('JSD_need','KC_JSD_population'),('Individual KC JSD (lower is better)','Population KC JSD (lower is better)')):
            for j,n in enumerate((10,50)):
                values=[next(r[key] for r in d['summaries'] if r['model']==m and r['N']==n) for m in models]
                ax.bar(np.arange(len(models))+(j-.5)*.39,values,.39,label='Top-'+str(n))
            ax.set_xticks(np.arange(len(models)),models,rotation=65,ha='right',fontsize=8)
            ax.set_ylim(0,1);ax.set_title(title,fontsize=11);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
            ax.legend(fontsize=9)
        fig.suptitle(ds+' | frozen scores, seed 2024',fontsize=13)
        fig.subplots_adjust(bottom=.28,top=.85,left=.05,right=.99,wspace=.12)
        folder=paper/ds;folder.mkdir(exist_ok=True)
        for ext in ('png','pdf'):fig.savefig(folder/('individual_population_JSD.'+ext),dpi=180,facecolor='white')
        plt.close(fig)
    write_json(paper/'report_receipt.json',{'source_complete_sha256':sha256(out/'complete.json'),
        'outputs':{p.relative_to(paper).as_posix():sha256(p) for p in paper.rglob('*') if p.is_file() and p.name!='report_receipt.json'}})
    print('Report: '+str(target),flush=True)


JS = r'''
const D=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id);
const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const f=x=>Number(x).toFixed(4),pct=x=>(100*x).toFixed(2)+'%';
const tab=(head,rows)=>'<div class="scroll"><table><thead><tr>'+head.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const opt=(value,label)=>'<option value="'+esc(value)+'">'+esc(label??value)+'</option>';
$('ds').innerHTML=Object.keys(D.datasets).map(x=>opt(x)).join('');
$('method').innerHTML=D.models.filter(x=>!['E0','Rule'].includes(x)).map(x=>opt(x)).join('');$('method').value='TransE';
function state(){return {ds:$('ds').value,d:D.datasets[$('ds').value],n:Number($('n').value),m:$('method').value};}
function highlight(r,rows,key,high=false){let vals=[...new Set(rows.filter(x=>x.model!=='Rule').map(x=>x[key]))].sort((a,b)=>high?b-a:a-b);let v=r[key],s=f(v);return r.model==='Rule'?s:Math.abs(v-vals[0])<1e-12?'<b>'+s+'</b>':Math.abs(v-vals[1])<1e-12?'<u>'+s+'</u>':s;}
function shareTable(profiles,names){let keys=Object.keys(profiles),total=profiles[keys[0]].length;let ids=Array.from({length:total},(_,k)=>k).sort((a,b)=>Math.max(...keys.map(x=>profiles[x][b]))-Math.max(...keys.map(x=>profiles[x][a]))||a-b).slice(0,15);let rows=ids.map(k=>['kc'+k+' '+esc(names[k]),...keys.map(x=>pct(profiles[x][k]))]);rows.push(['其他',...keys.map(x=>pct(profiles[x].reduce((a,b)=>a+b,0)-ids.reduce((a,k)=>a+profiles[x][k],0)))]);return {ids,html:tab(['知识点',...keys],rows)};}
function population(){let {d,n,m}=state(),p=d.population[n],keys=['Rule','E0',m],profiles=Object.fromEntries(keys.map(k=>[k,p[k].map(v=>v/n)])),s=shareTable(profiles,d.names);$('popTable').innerHTML=s.html;let colors=['#2764d2','#d74945','#27854d'];let h=65+s.ids.length*35,w=1100,max=Math.max(.05,...s.ids.flatMap(k=>keys.map(x=>profiles[x][k])));let svg=`<svg role="img" aria-label="规则与模型知识点份额" viewBox="0 0 ${w} ${h}"><rect width="100%" height="100%" fill="white"/>`;keys.forEach((key,j)=>svg+=`<text x="${200+j*180}" y="20" fill="${colors[j]}" font-size="14">${esc(key)}</text>`);s.ids.forEach((k,i)=>{let y=50+i*35;svg+=`<text x="10" y="${y+10}" font-size="13">kc${k}</text>`;keys.forEach((key,j)=>{let len=profiles[key][k]/max*800;svg+=`<rect x="100" y="${y+j*8}" width="${len}" height="7" fill="${colors[j]}"><title>${esc(key)} / kc${k} ${esc(d.names[k])}: ${pct(profiles[key][k])}</title></rect>`;});});svg+=`<text x="100" y="${h-5}" font-size="12">条形从0起，最长刻度 ${pct(max)}；完整值见下表</text></svg>`;$('popChart').innerHTML=svg;}
function cases(){let {d,n,m}=state(),c=d.cases[Number($('case').value)||0],keys=['Rule','E0',m],colors=['#2764d2','#d74945','#27854d'],profiles=c.profiles[n];let max=Math.max(...keys.flatMap(k=>profiles[k].map(v=>v/n))),cols=12,rows=Math.ceil(d.concepts/cols),width=cols*38,height=rows*38+20;
 $('caseInfo').innerHTML='<p><strong>uid'+c.uid+'</strong> · '+esc(c.label)+'；E0 Top-10平均原公式距离差 '+f(c.E0_distance_regret_Top10)+'。圆面积比例在三张图中完全一致。</p>';
 $('caseGrid').innerHTML=keys.map((key,j)=>{let svg=`<svg role="img" aria-label="${esc(key)}知识点推荐份额" viewBox="0 0 ${width} ${height}">`;profiles[key].forEach((v,k)=>{let x=19+(k%cols)*38,y=19+Math.floor(k/cols)*38,r=v>0?Math.sqrt((v/n)/max)*13:1.3;svg+=`<circle cx="${x}" cy="${y}" r="${r}" fill="${v>0?colors[j]:'#ccd5de'}" fill-opacity=".85"><title>kc${k} ${esc(d.names[k])}: ${pct(v/n)}</title></circle>`;if(v>0)svg+=`<text x="${x}" y="${y+18}" text-anchor="middle" font-size="8">${k}</text>`;});return '<article><strong style="color:'+colors[j]+'">'+esc(key)+(key==='Rule'?'：蓝色规则最优':'')+'</strong>'+svg+'</svg></article>';}).join('');
 $('caseTable').innerHTML=tab(['模型','个人需求JSD ↓','知识点找回比例 ↑','规则习题交集 ↑','原公式距离差 ↓'],keys.map(k=>{let x=c.metrics[n][k];return [esc(k),f(x.JSD_need),pct(x.KC_rule_recovery),pct(x.Item_rule_overlap),f(x.distance_regret)];}));}
function update(reset=false){let {d,n,m}=state(),rows=d.summaries.filter(x=>x.N===n);if(reset){$('case').innerHTML=d.cases.map((c,i)=>opt(i,c.label+' / uid'+c.uid)).join('');}
 $('results').innerHTML=tab(['模型','Ada ↑','NOV ↑','个人需求JSD ↓','群体知识点JSD ↓','群体知识点TV ↓','ItemGini ↓','KCGini ↓','习题覆盖率','知识点覆盖率','DED ↓'],rows.map(r=>[esc(r.model),...['Ada','KG4Ex-NOV-Set','JSD_need','KC_JSD_population','KC_TV_population','ItemGini','KCGini'].map(k=>highlight(r,rows,k,['Ada','KG4Ex-NOV-Set'].includes(k))),pct(r.ItemCoverage),pct(r.KCCoverage),highlight(r,rows,'DED')]));
 $('fidelity').innerHTML=tab(['模型','规则Top-N习题交集','允许规则边界并列替代','落在规则Top-50内','知识点找回比例','平均掌握度乘积','平均遗忘度','原公式距离差 ↓','Ada ΔE0','NOV ΔE0','质量参考预算'],rows.map(r=>[esc(r.model),pct(r.Item_rule_overlap),pct(r.Item_rule_overlap_tie_aware),pct(r.Item_in_rule_top50),pct(r.KC_rule_recovery),f(r.mastery_product_mean),f(r.forgetting_mean),f(r.distance_regret),f(r.Ada_delta_E0),f(r['KG4Ex-NOV-Set_delta_E0']),r.model==='Rule'?'规则参照':r.quality_budget_pass?'通过':'<span class="warning">超出</span>']));
 $('ties').innerHTML=tab(['模型','全题库恒分学生比例','当前N边界并列学生比例','边界同分题数均值'],rows.filter(r=>r.constant_score_student_share>0||r.boundary_tied_student_share>0).map(r=>[esc(r.model),pct(r.constant_score_student_share),pct(r.boundary_tied_student_share),r.mean_boundary_tie_count.toFixed(1)]));
 population();cases();}
$('ds').onchange=()=>update(true);$('n').onchange=()=>update();$('method').onchange=()=>update();$('case').onchange=cases;update(true);
'''
