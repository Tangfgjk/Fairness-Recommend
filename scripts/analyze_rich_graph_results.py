"""Validate completed rich-graph runs and quantify all-N controlled contrasts."""
import sys,csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from debias.io import DATASETS,read_json,write_json,sha256
from rich_graph import ARMS
RUN=ROOT/'runs/rich_graph_seed2024_20261113'
OUT=ROOT/'runs/论文格式文档统计/rich_graph_seed2024_20261113'
KEYS=['Ada','KG4Ex-NOV-Set','DED','ItemGini','KCGini','ItemCoverage','KCCoverage','UniqueSetRatio','ListJaccardDistance']
LOW={'DED','ItemGini','KCGini'}

def save_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    receipts={};deltas=[];contrasts=[];quality=[]
    text=['# 丰富教育图首轮实验结果分析（2026-11-17）','',
        '三个数据集、seed2024、25轮。18个逻辑结果均完成，其中Eedi R2复用R0，实际17次训练。已校验各complete.json列出的全部输出SHA256。结论为单种子探索性观察。',
        'R0为本轮两层基础图；R1加习题关联；R2加知识点共现；R3加两类关联；R4加对错历史；R5全部关系。以下主归因相对R0，不与旧G3混用。',
        'Ada/NOV/覆盖/列表差异越高越好；DED/Gini越低越好。NOV为KG4Ex-NOV-Set。覆盖比例差值乘100为百分点。均值是10个N的等权描述，不代替逐N验收。','']
    for ds in DATASETS:
        models={};configs={}
        for arm in ARMS:
            folder=RUN/ds/arm/'seed2024';receipt=read_json(folder/'complete.json')
            for name,h in receipt['outputs'].items():
                if sha256(folder/name)!=h:raise ValueError(f'Output changed: {folder/name}')
            receipts[str(folder.relative_to(ROOT))]=sha256(folder/'complete.json')
            models[arm]=read_json(folder/'metrics.json');configs[arm]=read_json(folder/'run_config.json')
            if not (folder/'alias.json').exists():
                if len(list((folder/'epochs').glob('*.json')))!=25:raise ValueError('Missing epochs')
        if len({m['context_hash'] for m in models.values()})!=1:raise ValueError('Mixed cohorts')
        base={k:v for k,v in configs['R0'].items() if k!='arm'}
        if any({k:v for k,v in c.items() if k!='arm'}!=base for c in configs.values()):raise ValueError('Uncontrolled configuration change')
        text += [f'## {ds}', '', '### Top-10原始指标', '', '|模型|'+'|'.join(KEYS)+'|','|'+'---|'*(len(KEYS)+1)]
        for arm,m in models.items():
            text+=['|'+arm+'|'+'|'.join(f"{m['top_n']['10'][k]:.6f}" for k in KEYS)+'|']
        text+=['','### 相对R0质量预算（全部N）','','|模型|Ada不通过的N|NOV不通过的N|最小ΔAda|最小ΔNOV|','|---|---|---|---|---|']
        for arm,m in models.items():
            da=[];dn=[]
            for n in range(5,51,5):
                vals=m['top_n'][str(n)];b=models['R0']['top_n'][str(n)]
                da.append(vals['Ada']-b['Ada']);dn.append(vals['KG4Ex-NOV-Set']-b['KG4Ex-NOV-Set'])
                deltas.append(dict(dataset=ds,arm=arm,N=n,**{k:vals[k]-b[k] for k in KEYS}))
            fa=[n for n,d in zip(range(5,51,5),da) if d<-.01-1e-12];fn=[n for n,d in zip(range(5,51,5),dn) if d<-.03-1e-12]
            row=dict(dataset=ds,arm=arm,Ada_failed_Ns=str(fa),NOV_failed_Ns=str(fn),min_delta_Ada=min(da),min_delta_NOV=min(dn));quality.append(row)
            text += [f'|{arm}|{fa}|{fn}|{min(da):+.6f}|{min(dn):+.6f}|']
        text += ['','### 逐指标改善的N数量与平均变化','','|对比|指标|改善N数/10|平均变化|','|---|---|---|---|']
        for a,b in [('R1','R0'),('R2','R0'),('R3','R0'),('R4','R0'),('R5','R0'),('R5','R3'),('R5','R4')]:
            for k in KEYS:
                changes=np.array([models[a]['top_n'][str(n)][k]-models[b]['top_n'][str(n)][k] for n in range(5,51,5)])
                count=int(((changes*(-1 if k in LOW else 1))>1e-12).sum())
                contrasts.append(dict(dataset=ds,comparison=a+'-'+b,metric=k,improved_Ns=count,mean_delta=float(changes.mean())))
                text += [f'|{a}−{b}|{k}|{count}|{changes.mean():+.6f}|']
    text += ['','## 解释与后续方向','',
        '- Eedi：R5的Ada损失全N在预算内，但DED在全部N变差；Top-5/10覆盖和差异有收益，覆盖在N≥20不再改善。不能表述为需求曝光去偏成功。',
        '- Algebra2005：R1在N≥15的DED、习题覆盖和列表距离全部改善，质量全N在预算内；Top-5/10却更集中。R5有较广的覆盖收益，但N=25至50的Ada损失超过0.01；R4也有多个不通过位置。',
        '- XES：R2全N习题覆盖改善、10/10知识点Gini改善，DED改善集中在N=10、15、20、25，质量均在预算内。R3的Ada/NOV全N改善，但知识点Gini全N变差。R5更偏向教育质量收益，缺少全面曝光收益。',
        '- 不预设R5为主模型。先检查关系通道消息尺度、共享邻居造成的平滑和历史边密度，必要时再对同图通道归一化/融合做受控实验。当前结果不支持继续无条件加边或加深。',
        '', '## 同图重复结果的归因限制','',
        'Eedi R1与R3的graph_receipt（除arm）相同，run_config（除arm）相同，检查的第1/2/25轮正例抽样计数相同，但loss与最终排名不同。deterministic=False；GPU数值非确定性可能导致训练分化，但尚未排除其他恢复/运行因素。因此不能把该差异归因于不存在的KC边，也不把很小提升作为稳定增益。',
        '建议先检查同图可重复性与通道消息范数，再投入新的结构设计；无需为了本次结果分析重训任何模型。',
        '', '原始指标、checkpoint、来源和完整Top-N列表仍留在原运行目录；本分析未修改模型或原始指标。']
    (OUT/'实验结果分析_20261117.md').write_text('\n'.join(text),encoding='utf-8')
    save_csv(OUT/'相对R0逐N变化_20261117.csv',deltas)
    save_csv(OUT/'模块对照汇总_20261117.csv',contrasts)
    save_csv(OUT/'质量预算检查_20261117.csv',quality)
    write_json(OUT/'analysis_receipts_20261117.json',receipts)
    print(OUT/'实验结果分析_20261117.md')

if __name__=='__main__':main()
