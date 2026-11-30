"""Extend the existing standalone report; frozen metrics/rankings stay unchanged."""
import argparse
import csv
from pathlib import Path
import sys
import json
import shutil

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from debias.io import read_json,write_json,sha256
from e0_rule_fidelity import joint_states
from scripts.run_final_dropzero_three_seeds import dataset_config
from need_alignment_distance_views import density_grid,state_summary,JS

RUN='model_need_alignment_seed2024_20261130'


def build():
    out=ROOT/'runs/探索性实验'/RUN
    paper=ROOT/'runs/论文格式文档统计'/RUN
    extra=out/'distance_views_20261130';extra.mkdir(exist_ok=True)
    receipt=read_json(out/'complete.json')['outputs']
    data=read_json(out/'report_data.json')
    sources={}
    def checked(path):
        h=sha256(path);sources[str(path.resolve())]=h
        return h
    for rel in ('report_data.json','all_models_all_N.csv'):
        if checked(out/rel)!=receipt[rel]:raise ValueError('Frozen diagnostic output changed')
    frozen=read_json(out/'source_manifest.json')['files']
    extension={'version':1,'bins':40,'datasets':{},'source_report_complete_sha256':checked(out/'complete.json')}
    checks=[]
    for ds,d in data['datasets'].items():
        print(ds+': exact state coordinates and mass-preserving population views',flush=True)
        cfg=dataset_config(ds);front=cfg.data_root/ds/'front_features'
        paths=[cfg.graph/'Q.txt',front/'stu2know_mastery.json',front/'stu2know_forget.json',cfg.graph/'stu2ex_recommend_full_precision.json']
        for p in paths:
            expected=frozen.get(str(p.resolve()),frozen.get(p.relative_to(ROOT).as_posix()))
            if expected is None or checked(p)!=expected:raise ValueError('State source is not the frozen source')
        rp=out/ds/'ranked_top50.npz'
        if checked(rp)!=receipt[rp.relative_to(out).as_posix()]:raise ValueError('Frozen ranking changed')
        with np.load(rp,allow_pickle=False) as r:
            uids=r['uids'];ranks={m:r[m] for m in data['models']}
        q=np.loadtxt(paths[0],delimiter=',')
        mastery,forget,rebuilt=joint_states(read_json(paths[1]),read_json(paths[2]),q)
        mastery,forget=mastery[uids],forget[uids]
        distance=np.asarray(read_json(paths[3]),float)[uids]
        if not np.allclose(rebuilt[uids],distance,atol=1e-10,rtol=0):raise ValueError('State-plane geometry does not reproduce the original rule')
        uidrow={int(u):i for i,u in enumerate(uids)}
        lookup={(r['model'],r['N']):r for r in d['summaries']}
        profiles={'cases':{},'population':{}}
        for n in (10,50):
            profiles['population'][str(n)]={}
            ref_distance=lookup['Rule',n]['model_distance']
            for m in data['models']:
                rank=ranks[m][:,:n]
                a,b,dist=[np.take_along_axis(v,rank,axis=1) for v in (mastery,forget,distance)]
                bins=density_grid(a,b)
                summary={'mastery_mean':float(a.mean()),'forgetting_mean':float(b.mean()),
                         'mean_distance':float(dist.mean()),'distance_regret':float(dist.mean()-ref_distance),'slots':int(a.size)}
                for key,old_key in [('mastery_mean','mastery_product_mean'),('forgetting_mean','forgetting_mean'),
                                    ('mean_distance','model_distance'),('distance_regret','distance_regret')]:
                    error=abs(summary[key]-lookup[m,n][old_key]);checks.append(error)
                    if error>1e-10:raise ValueError('New figure values differ from frozen summary')
                profiles['population'][str(n)][m]={'bins':bins,'summary':summary}
        for c in d['cases']:
            uid=c['uid'];i=uidrow[uid];profiles['cases'][str(uid)]={}
            for n in (10,50):
                profiles['cases'][str(uid)][str(n)]={}
                for m in data['models']:
                    points=[[int(e),j+1,float(mastery[i,e]),float(forget[i,e]),float(distance[i,e])]
                            for j,e in enumerate(ranks[m][i,:n])]
                    summary=state_summary(points,c['metrics'][str(n)]['Rule']['model_distance'])
                    if abs(summary['distance_regret']-c['metrics'][str(n)][m]['distance_regret'])>1e-10:
                        raise ValueError('Case distance differs from frozen per-student statistic')
                    profiles['cases'][str(uid)][str(n)][m]={'points':points,'summary':summary}
        extension['datasets'][ds]=profiles
        # Standalone scientific figure for the middle illustrative student.
        c=d['cases'][1];uid=str(c['uid']);n='10';models=['Rule','E0','TransE'];colors=['#2764d2','#d74945','#27854d']
        fig,axes=plt.subplots(1,3,figsize=(12,4.7),sharex=True,sharey=True)
        for ax,m,color in zip(axes,models,colors):
            p=np.asarray(profiles['cases'][uid][n][m]['points'])
            pts,count=np.unique(p[:,2:4],axis=0,return_counts=True)
            ax.scatter(pts[:,0],pts[:,1],s=count*30,color=color,alpha=.7)
            for radius in (.1,.2,.4,.6,.8,1):ax.add_patch(Circle((.8,.8),radius,fill=False,color='#a4afba',ls=':',lw=.7))
            ax.axvline(.8,color='#6b7a88',ls='--',lw=.8);ax.axhline(.8,color='#6b7a88',ls='--',lw=.8)
            ax.scatter([.8],[.8],marker='+',s=90,color='black');ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',xlabel='Mastery product M',title=m)
            ax.grid(alpha=.15);r=profiles['cases'][uid][n][m]['summary']
            ax.text(.02,.03,'Mean d = '+f'{r["mean_distance"]:.4f}',transform=ax.transAxes,fontsize=10)
        axes[0].set_ylabel('Mean KC forgetting F');fig.suptitle(ds+' | uid'+uid+' | Top-10 | target (0.8, 0.8)')
        fig.tight_layout();folder=paper/ds;folder.mkdir(exist_ok=True)
        fig.savefig(folder/'mastery_forgetting_distance_case.png',dpi=180,facecolor='white');plt.close(fig)
    for p in (Path(__file__),ROOT/'need_alignment_distance_views.py',ROOT/'e0_rule_fidelity.py'):
        checked(p)
    write_json(extra/'state_coordinates.json',extension)
    write_json(extra/'source_manifest.json',{'files':sources})
    write_json(extra/'validation.json',{'frozen_summary_comparisons':len(checks),'max_absolute_error':max(checks),
        'state_formula_reproduces_original_full_precision_distance':True,'all_population_histograms_preserve_slots':True,
        'frozen_metrics_modified':False,'training':False,'neural_inference':False})
    target=paper/'统计结果.html';archive=paper/'_历史版本';archive.mkdir(exist_ok=True)
    base=archive/'统计结果_仅知识点构成_20261130.html'
    if not base.exists():
        if 'id="distance-data"' in target.read_text(encoding='utf-8'):raise ValueError('Missing original report backup')
        original_receipt=read_json(paper/'report_receipt.json')
        if sha256(target)!=original_receipt['outputs']['统计结果.html']:raise ValueError('Report has other edits; do not overwrite')
        shutil.copy2(target,base)
        shutil.copy2(paper/'report_receipt.json',archive/'report_receipt_仅知识点构成_20261130.json')
    elif sha256(target)!=read_json(paper/'distance_views_receipt.json')['updated_report_sha256']:
        raise ValueError('Distance report has other edits; do not overwrite')
    html=base.read_text(encoding='utf-8')
    old='<h2>3. 个人知识点图：蓝色规则、红色E0、绿色对比模型</h2>'
    new='<h2>3. 推荐结果离规则需求有多远？</h2>'
    if html.count(old)!=1:raise ValueError('Report layout changed')
    html=html.replace(old,new)
    oldpara='<p>每一格固定对应一个知识点，三张图的格点位置一致，圆面积表示推荐份额。灰点表示该列表没有分配到该知识点。<strong>坐标只是知识点编号，不表示语义远近或先修距离；不能用图上两点的欧氏距离判断教育差距。</strong></p>'
    html=html.replace(oldpara,'<p>下面用两种不同的量表达“远近”：JSD标尺看知识点分配偏离；掌握度—遗忘度平面看每道推荐题到原公式目标的距离。两者不混为一种距离。</p>')
    oldgrid='<div id="caseGrid" class="grid3"></div>'
    newgrid='''<div class="controls"><label>距离图范围 <select id="distanceScope"><option value="personal">当前示例学生</option><option value="population">全体测试学生</option></select></label></div>
<h3>3.1 知识点分配：JSD偏离标尺</h3><div id="distanceRuler"></div>
<p class="muted">横轴0—1表示与蓝色规则参照的JSD，越靠左越匹配。它不是知识点间的先修距离；红点和绿点之间的横向差，也不等于两个模型彼此的JSD。</p>
<h3>3.2 习题状态：到目标（0.8，0.8）的真实公式距离</h3>
<p><strong>看圆心离黑色十字有多远。</strong>横轴是习题关联知识点的掌握度乘积M，纵轴是平均遗忘度F；两个轴刻度相同。灰色同心虚线表示到目标点距离相同，半径依次为0.1、0.2、0.4、0.6、0.8、1.0。圆点更接近十字，原人工距离更小。这里的点代表推荐习题，不是知识点。</p>
<div id="statePlanes" class="grid3"></div><p id="stateCaption" class="muted"></p><div id="stateTable"></div>
<p class="note">蓝色Rule选的是题库中距离最小的Top-N，不保证蓝点就在十字上。平均距离逐题计算后求平均；不是先取平均坐标、再求该坐标到目标的距离。下表的距离差则以Rule的平均距离为基准。</p>
<details><summary>辅助视图：知识点构成格点图（位置不表示距离）</summary><p>同一知识点位置固定，圆面积表示份额；编号格点间隔不是教育距离。</p><div id="caseGrid" class="grid3"></div></details>'''
    if html.count(oldgrid)!=1:raise ValueError('Missing original case grid')
    html=html.replace(oldgrid,newgrid)
    html=html.replace('<div id="caseTable"></div>','<h3>当前示例学生的知识点匹配（个人口径）</h3><div id="caseTable"></div>')
    html=html.replace('。圆面积比例在三张图中完全一致。','。可切换当前学生与全体测试学生的距离图。')
    suffix='</main></body></html>'
    data_json=json.dumps(extension,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    html=html.replace(suffix,'<script id="distance-data" type="application/json">'+data_json+'</script><script>'+JS+'</script>'+suffix)
    target.write_text(html,encoding='utf-8')
    write_json(extra/'complete.json',{'outputs':{p.name:sha256(p) for p in extra.iterdir() if p.is_file() and p.name!='complete.json'},
        'base_report_sha256':sha256(base),'updated_report_sha256':sha256(target)})
    write_json(paper/'distance_views_receipt.json',{'base_report':str(base),'base_report_sha256':sha256(base),
        'updated_report_sha256':sha256(target),'extension_complete_sha256':sha256(extra/'complete.json'),
        'renderer_sha256':sha256(Path(__file__)),'view_functions_sha256':sha256(ROOT/'need_alignment_distance_views.py')})
    write_json(paper/'report_receipt.json',{'source_complete_sha256':sha256(out/'complete.json'),
        'distance_extension_complete_sha256':sha256(extra/'complete.json'),
        'outputs':{p.relative_to(paper).as_posix():sha256(p) for p in paper.rglob('*') if p.is_file() and p.name!='report_receipt.json'}})
    print('Updated: '+str(target),flush=True)


if __name__=='__main__':
    build()
