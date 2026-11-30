"""Add meaningful distance views without changing frozen analytical results."""
import numpy as np


def state_summary(points, reference_mean):
    """Rows are [exercise, rank, mastery product, mean forgetting, distance]."""
    a = np.asarray(points, dtype=float)
    if a.ndim != 2 or a.shape[1] != 5 or not len(a) or not np.isfinite(a).all():
        raise ValueError('Nonempty finite exercise-state rows required')
    if ((a[:, 2:4] < 0) | (a[:, 2:4] > 1)).any():
        raise ValueError('Educational state outside [0,1]')
    calculated = np.hypot(a[:, 2]-.8, a[:, 3]-.8)
    if not np.allclose(calculated, a[:, 4], rtol=0, atol=1e-10):
        raise ValueError('State geometry differs from original distance')
    return {'mastery_mean': float(a[:, 2].mean()), 'forgetting_mean': float(a[:, 3].mean()),
            'mean_distance': float(a[:, 4].mean()),
            'distance_regret': float(a[:, 4].mean()-reference_mean), 'slots': len(a)}


def density_grid(mastery, forgetting, bins=40):
    """Count every recommendation slot, including repeats across different users."""
    m, f = np.asarray(mastery, float).ravel(), np.asarray(forgetting, float).ravel()
    if m.shape != f.shape or not len(m) or not np.isfinite(m).all() or not np.isfinite(f).all():
        raise ValueError('Aligned finite nonempty states required')
    if ((m<0)|(m>1)|(f<0)|(f>1)).any():
        raise ValueError('State outside plotting domain')
    h, _, _ = np.histogram2d(m, f, bins=bins, range=((0,1),(0,1)))
    if h.sum()!=len(m):
        raise ValueError('Density view lost recommendation slots')
    # Sparse exact counts; the JS view uses cell centers only for drawing.
    ix, iy = np.nonzero(h)
    return [[int(x), int(y), int(h[x,y])] for x,y in zip(ix,iy)]


JS = r'''
const V=JSON.parse(document.getElementById('distance-data').textContent);
function rulerSvg(values,title){
 const keys=['Rule','E0',state().m],colors=['#2764d2','#d74945','#27854d'];
 const left=130,right=850,width=1040,height=210;
 let s=`<svg role="img" aria-label="${esc(title)}，横轴JSD从0到1" viewBox="0 0 ${width} ${height}"><rect width="100%" height="100%" fill="white"/><text x="130" y="23" font-size="15">${esc(title)}</text>`;
 for(let t=0;t<=5;t++){let v=t/5,x=left+(right-left)*v;s+=`<line x1="${x}" x2="${x}" y1="38" y2="168" stroke="#e2e8ef"/><text x="${x}" y="193" text-anchor="middle" font-size="13">${v.toFixed(1)}</text>`;}
 keys.forEach((k,j)=>{let y=60+j*45,x=left+(right-left)*values[k];s+=`<text x="15" y="${y+5}" font-size="15" fill="${colors[j]}">${esc(k)}</text><line x1="${left}" x2="${x}" y1="${y}" y2="${y}" stroke="${colors[j]}" stroke-width="3"/><circle cx="${x}" cy="${y}" r="7" fill="${colors[j]}"/><text x="${x+13}" y="${y+5}" font-size="14">${f(values[k])}</text>`;});
 return s+'</svg>';
}
function statePlane(points,colors,index,label,population,maxCount){
 const size=420,L=65,T=36,S=305,x=v=>L+v*S,y=v=>T+(1-v)*S;
 let svg=`<svg role="img" aria-label="${esc(label)}掌握度乘积和平均遗忘度" viewBox="0 0 ${size} 410"><rect width="100%" height="100%" fill="white"/>`;
 for(let j=0;j<=5;j++){let t=j/5;svg+=`<line x1="${x(t)}" x2="${x(t)}" y1="${y(0)}" y2="${y(1)}" stroke="#e5eaf0"/><line x1="${x(0)}" x2="${x(1)}" y1="${y(t)}" y2="${y(t)}" stroke="#e5eaf0"/><text x="${x(t)}" y="${y(0)+20}" text-anchor="middle" font-size="12">${t.toFixed(1)}</text><text x="${L-10}" y="${y(t)+4}" text-anchor="end" font-size="12">${t.toFixed(1)}</text>`;}
 svg+=`<defs><clipPath id="plane-${index}"><rect x="${L}" y="${T}" width="${S}" height="${S}"/></clipPath></defs><g clip-path="url(#plane-${index})">`;
 for(const radius of [.1,.2,.4,.6,.8,1])svg+=`<circle cx="${x(.8)}" cy="${y(.8)}" r="${radius*S}" fill="none" stroke="#a4afba" stroke-dasharray="3 5" stroke-opacity=".6"><title>到目标点的原公式距离 d=${radius}</title></circle>`;
 svg+=`<line x1="${x(.8)}" x2="${x(.8)}" y1="${y(0)}" y2="${y(1)}" stroke="#334c61" stroke-dasharray="6 4"/><line x1="${x(0)}" x2="${x(1)}" y1="${y(.8)}" y2="${y(.8)}" stroke="#334c61" stroke-dasharray="6 4"/>`;
 points.forEach(p=>{let r=12*Math.sqrt(p.count/maxCount);svg+=`<circle cx="${x(p.m)}" cy="${y(p.f)}" r="${r}" fill="${colors[index]}" fill-opacity=".68" stroke="${colors[index]}" stroke-width=".5"><title>${esc(label)}: ${esc(p.tip)}</title></circle>`;});
 svg+=`</g><path d="M ${x(.8)-7} ${y(.8)} H ${x(.8)+7} M ${x(.8)} ${y(.8)-7} V ${y(.8)+7}" stroke="#111" stroke-width="2.2"/><text x="${x(.8)-8}" y="${y(.8)-12}" text-anchor="end" font-size="12">目标(0.8,0.8)</text><rect x="${L}" y="${T}" width="${S}" height="${S}" fill="none" stroke="#668094"/><text x="${L+S/2}" y="${y(0)+48}" text-anchor="middle" font-size="14">掌握度乘积 M →</text><text x="18" y="${T+S/2}" text-anchor="middle" transform="rotate(-90 18 ${T+S/2})" font-size="14">知识点平均遗忘度 F →</text></svg>`;
 return '<article><strong style="color:'+colors[index]+'">'+esc(label)+'</strong>'+svg+'</article>';
}
function renderDistanceViews(){
 let {ds,d,n,m}=state(),v=V.datasets[ds],c=d.cases[Number($('case').value)||0],keys=['Rule','E0',m],colors=['#2764d2','#d74945','#27854d'],pop=$('distanceScope').value==='population';
 if(pop){
  let rows=Object.fromEntries(d.summaries.filter(r=>r.N===n).map(r=>[r.model,r]));
  $('distanceRuler').innerHTML=rulerSvg(Object.fromEntries(keys.map(k=>[k,rows[k].JSD_need])),'全体测试学生：个人需求JSD的平均值 ↓')+rulerSvg(Object.fromEntries(keys.map(k=>[k,rows[k].KC_JSD_population])),'全体测试学生：先合并知识点份额，再算群体JSD ↓');
 }else{
  $('distanceRuler').innerHTML=rulerSvg(Object.fromEntries(keys.map(k=>[k,c.metrics[n][k].JSD_need])),'uid'+c.uid+'：知识点分配相对规则需求的JSD ↓');
 }
 let prepared={},summaries={};
 for(const k of keys){
  if(pop){
   let p=v.population[String(n)][k];summaries[k]=p.summary;
   prepared[k]=p.bins.map(([i,j,count])=>({m:(i+.5)/V.bins,f:(j+.5)/V.bins,count,tip:'M区间['+(i/V.bins).toFixed(3)+','+((i+1)/V.bins).toFixed(3)+']；F区间['+(j/V.bins).toFixed(3)+','+((j+1)/V.bins).toFixed(3)+']；推荐次数 '+count}));
  }else{
   let p=v.cases[String(c.uid)][String(n)][k];summaries[k]=p.summary;let merged=new Map();
   for(const [e,rank,a,b,dist] of p.points){let key=String(a)+'|'+String(b);if(!merged.has(key))merged.set(key,{m:a,f:b,count:0,items:[],distance:dist});let z=merged.get(key);z.count++;z.items.push('ex'+e+'(排名'+rank+')');}
   prepared[k]=[...merged.values()].map(z=>({...z,tip:'M='+f(z.m)+'，F='+f(z.f)+'，到目标距离='+f(z.distance)+'；'+z.items.join('、')}));
  }
 }
 let maxCount=Math.max(...keys.flatMap(k=>prepared[k].map(p=>p.count)));
 $('statePlanes').innerHTML=keys.map((k,j)=>statePlane(prepared[k],colors,j,k,pop,maxCount)).join('');
 $('stateCaption').innerHTML=pop?'全体 '+d.students+' 名测试学生，每模型 '+(d.students*n)+' 个推荐位置；按0.025×0.025分箱，圆面积表示该区间的推荐次数，位置取区间中心。三个面板大小尺度一致。下面的平均距离来自每道题的完整精度原始坐标，不由分箱中心估算。':'uid'+c.uid+'，每模型 '+n+' 道推荐题。圆心是每题真实的(M,F)；同坐标的题合并，圆面积表示题数。三个面板大小尺度一致，悬停可查看习题和坐标。';
 $('stateTable').innerHTML=tab(['模型','平均掌握度乘积 M','平均遗忘度 F','平均到(0.8,0.8)距离 ↓','相对Rule的平均距离差 ↓','推荐位置数'],keys.map(k=>{let r=summaries[k];return [esc(k),f(r.mastery_mean),f(r.forgetting_mean),f(r.mean_distance),f(r.distance_regret),r.slots];}));
}
const originalCaseRenderer=cases;
cases=function(){originalCaseRenderer();renderDistanceViews();};
$('case').onchange=cases;
$('distanceScope').onchange=renderDistanceViews;
renderDistanceViews();
'''
