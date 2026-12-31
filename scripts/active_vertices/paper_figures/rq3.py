"""Figures of RQ3. usage: rq3.py ARTIFACTS OUT_FOLDER"""
import sys,json,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from nnets_transformer.phases.graph import KINDS
from nnets_transformer.phases.between import principal
from nnets_transformer.phases.between_page import transitions,counted
O=Path(sys.argv[1]); D=Path(sys.argv[2]); C={'global-mean_0.50':'Global mean','position-mean_0.95':'Position mean','resampled-donor_0.90':'Resampled donor'}
K={'Start':'#2a78d6','Fast rise':'#eb6834','Slow rise':'#1baf7a','Plateau':'#eda100','Fall':'#e87ba4'}; ink,mu='#14110f','#6b6459'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'text.color':ink,'axes.edgecolor':'#b9b4a8','xtick.color':ink,'ytick.color':ink})
def save(f,n): f.savefig(D/f'{n}.pdf',bbox_inches='tight'); f.savefig(D/f'{n}.png',dpi=150,bbox_inches='tight')
main=O/'configurations'/next(iter(C)); sim={n:json.loads((O/'configurations'/n/'graph_similarity.json').read_text()) for n in C}
# 1. distances between kinds, and every checkpoint on the first two components
b=pd.read_parquet(main/'graph_between.parquet'); d=b[(b.group=='All metrics')&(b.over=='both')].set_index(['a','b']).distance.unstack().loc[KINDS,KINDS]/sim[next(iter(C))]['All metrics']['any two']
f,(a,e)=plt.subplots(1,2,figsize=(7.2,3.3),gridspec_kw=dict(width_ratios=[1,1.15],wspace=.35)); im=a.imshow(d,cmap='Purples',vmin=.5,vmax=1.4)
for i in range(5):
    for j in range(5): a.text(j,i,f'{d.iloc[i,j]:.2f}',ha='center',va='center',color='white' if d.iloc[i,j]>1.05 else ink,fontsize=8,weight='bold' if i==j else None)
a.set_xticks(range(5),KINDS,rotation=35,ha='right'); a.set_yticks(range(5),KINDS); a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]; a.set_title('(a) Distance between networks',loc='left',fontsize=9)
x=pd.read_parquet(main/'graph_series.parquet'); names=[c for c in x if c not in('step','score','task','model')]; p,share,_=principal(x[names].to_numpy(float)); k=pd.read_parquet(main/'graph_checkpoints.parquet').kind.to_numpy(); 
if p[k=='Start',0].mean()>0: p[:,0]*=-1
r=np.random.default_rng(0)
for q in ('Slow rise','Plateau','Fall','Fast rise','Start'): m=k==q; e.scatter(p[m,0],p[m,1],s=4,color=K[q],alpha=.35,lw=0,label=q,rasterized=True)
h,l=e.get_legend_handles_labels(); o=[l.index(q) for q in KINDS]; g=e.legend([h[i] for i in o],KINDS,frameon=False,fontsize=7.5,markerscale=3,loc='upper center',bbox_to_anchor=(.5,-.17),ncol=5,handletextpad=.1,columnspacing=.8); [z.set_alpha(1) for z in g.legend_handles]
e.set_xlabel(f'component 1 ({share[0]:.0%})'); e.set_ylabel(f'component 2 ({share[1]:.0%})'); e.set_xticks([]); e.set_yticks([]); e.set_title('(b) Every checkpoint of every setting',loc='left',fontsize=9); save(f,'phase_differences')
# 2. common changes at the usual steps
S=[('Start','Fast rise'),('Fast rise','Slow rise'),('Slow rise','Plateau'),('Fast rise','Plateau')]; X=[]
for n in C:
    q=O/'configurations'/n; t=transitions(pd.read_parquet(q/'graph_changes.parquet'),pd.read_parquet(q/'graph_phases.parquet',columns=['task','model','phase','kind'])); X.append(counted(t,'level').reset_index().assign(conf=n))
X=pd.concat(X); X['net']=(X.up-X.down)/X.of; X['top']=np.maximum(X.up,X.down)/X.of; X=X[X[['a','b']].apply(tuple,axis=1).isin(S)]
u=X[X.conf==next(iter(C))].groupby('metric').top.max(); rows=u[u>=.4].index
part={'attn.q':'Q','attn.k':'K','attn.v':'V','attn.rot_q':'Q (rot)','attn.rot_k':'K (rot)','attn.z':'O','mlp.post':'MLP','embed':'Emb'}; cen={'betweenness':'betweenness','in_strength':'in-strength','out_strength':'out-strength','pagerank':'PageRank','closeness_in':'closeness-in','closeness_out':'closeness-out'}
def nice(m):
    if m.startswith('hub comp: '): c_,v=m[10:].split('/'); return f'{part.get(v,v)} in {cen[c_]} hubs'
    if m.startswith('hub churn: '): return 'turnover of '+cen[m[11:]]+' hubs'
    m=m.replace(' / chance',''); return {'edges_per_node':'edges per vertex'}.get(m,next((m.replace(z,cen[z]) for z in cen if m.startswith(z+' ')),m))
grp=lambda m:2 if m.startswith('hub comp') else 1 if m.startswith('hub churn') else 0
Z=X.pivot_table(index='metric',columns=['a','b','conf'],values='net'); first=lambda m:next(i for i,s in enumerate(S) if abs(Z.loc[m].get((*s,next(iter(C))),0))>=.4) if any(abs(Z.loc[m].get((*s,next(iter(C))),0))>=.4 for s in S) else 9
rows=sorted(rows,key=lambda m:(grp(m),first(m),m)); f,A=plt.subplots(1,4,figsize=(7.6,.21*len(rows)+1.5),sharey=True,gridspec_kw=dict(wspace=.07)); n_=X.groupby(['a','b']).of.max()
for a,s in zip(A,S):
    v=np.array([[Z.loc[m].get((*s,c),np.nan) for c in C] for m in rows]); im=a.imshow(v,cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto')
    for i in range(len(rows)):
        for j in range(len(C)):
            if np.isfinite(v[i,j]) and abs(v[i,j])>=.095: a.text(j,i,f'{v[i,j]*100:+.0f}'.replace('-','−'),ha='center',va='center',fontsize=6.3,color='white' if abs(v[i,j])>.62 else ink)
    a.set_xticks(range(len(C)),C.values(),rotation=60,ha='right',fontsize=7); a.set_yticks(range(len(rows)),[nice(m) for m in rows],fontsize=7); a.tick_params(length=0); [z.set_visible(False) for z in a.spines.values()]; a.set_title(f'{s[0]}\n→ {s[1].lower()} ({n_[s]})',fontsize=8)
    for i in range(1,len(rows)):
        if grp(rows[i])!=grp(rows[i-1]): a.axhline(i-.5,color=ink,lw=.8)
    a.axvline(.5,color='white',lw=3)
save(f,'phase_changes'); print(len(rows),rows)
# 3. size and task
f,A=plt.subplots(2,len(C),figsize=(7.2,3.7),sharex=True,sharey=True,gridspec_kw=dict(wspace=.08,hspace=.16))
for i,g_ in enumerate(('All metrics','Topology')):
    for a,(n,t) in zip(A[i],C.items()):
        q=sim[n][g_]; y=np.arange(5)
        for z,c,m,l in (('neither','#a39c8f','o','neither'),('same_task','#d1661f','^','same task'),('same_size','#2a6fbb','s','same size')): a.scatter([q[k_][z]/q['any two'] for k_ in KINDS],y,color=c,marker=m,s=26,label=l,zorder=3,edgecolor='white',lw=.6)
        for j,k_ in enumerate(KINDS): w=[q[k_][z]/q['any two'] for z in('same_size','same_task','neither')]; a.plot([min(w),max(w)],[j,j],color='#ddd7ca',lw=1.5,zorder=1)
        a.set_yticks(y,KINDS); a.invert_yaxis() if i==0 and n==next(iter(C)) else None; a.set_xlim(0,1.65); a.grid(axis='x',color='#eeeae0',lw=.6); a.set_axisbelow(True); a.tick_params(length=0)
        if i==0: a.set_title(t+', '+n.split('_')[1],fontsize=8.5,loc='left')
        else: a.set_xlabel('distance',fontsize=7.5)
    A[i,0].set_ylabel(['all measures','topology'][i])
f.legend(*A[0,0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,-.07)); save(f,'size_task')
