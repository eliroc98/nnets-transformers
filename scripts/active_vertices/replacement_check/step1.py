"""Is the task effect of position means and donors there before learning, does one task carry it, and does it follow how much the prompts vary?
Distance between two settings at one step: mean over metrics of |difference| in sd units. usage: step1.py ARTIFACTS PROMPTS_CSV"""
import sys,numpy as np,pandas as pd
from itertools import combinations
from pathlib import Path
from nnets_transformer.phases.graph import block
O=Path(sys.argv[1]); V=pd.read_csv(sys.argv[2],index_col=0); H=O/'replacement_check'; W=O/'configurations'
C={'global mean .50':W/'global-mean_0.50','global mean .95':W/'same_threshold/global_mean','position mean .95':W/'position-mean_0.95','resampled .90':W/'resampled-donor_0.90','resampled .95':W/'resampled-donor_0.95'}
B=[(0,0),(1,8),(16,128),(256,512),(1000,3000),(4000,10000),(11000,50000),(51000,143000)]; T=['induction','ioi','gendered_pronoun','greater_than','sva']; R=[]; Q=[]; E=[]
for n,f in C.items():
    s=pd.read_parquet(f/'graph_series.parquet'); names=[c for c in s if c not in('step','score','task','model') and s[c].std()>1e-12]; z=(s[names]-s[names].mean())/s[names].std(); z[['task','model','step']]=s[['task','model','step']]; topo=[c for c in names if block(c)=='Topology']
    e=s[s.step.between(0,8)].groupby(['model','task']).edges_per_node.mean().unstack()[T]; l=s[s.step>=51000].groupby(['model','task']).edges_per_node.mean().unstack()[T]; E.append(dict(conf=n,**{f'{t}, start':e[t].median() for t in T},**{f'{t}, late':l[t].median() for t in T}))
    for a,b in B:
        x=z[z.step.between(a,b)].groupby(['task','model'])[names].mean()
        for g,cols in (('all',names),('topology',topo)):
            v=x[cols].to_numpy(); k=list(x.index); D=np.abs(v[:,None]-v[None]).mean(2)
            for i,j in combinations(range(len(k)),2): Q.append((n,g,a,k[i][0],k[j][0],k[i][1]==k[j][1],D[i,j]))
Q=pd.DataFrame(Q,columns='conf group step t1 t2 same_size d'.split()); Q['same_task']=Q.t1==Q.t2
def effect(q): u=q[~q.same_size&~q.same_task].d.mean(); return pd.Series(dict(size=(u-q[q.same_size].d.mean())/u,task=(u-q[q.same_task].d.mean())/u))
print('## size effect and task effect by step: share of the distance between unrelated settings that disappears with the same size / the same task')
for g in ('all','topology'): print(g); r=Q[Q.group==g].groupby(['conf','step'],sort=False)[['d','same_size','same_task']].apply(effect).unstack('step').swaplevel(axis=1); print(r[[(a,k) for a,_ in B for k in('size','task')]].round(2).to_string())
print('\n## leaving out one task, steps from 4000, topology and all metrics')
L=[]
for t in [None]+T:
    q=Q[(Q.step>=4000)&(Q.t1!=t)&(Q.t2!=t)]
    for (n,g),v in q.groupby(['conf','group'],sort=False): L.append(dict(without=t or 'none',conf=n,group=g,**effect(v)))
L=pd.DataFrame(L); print(L.pivot_table(index=['group','conf'],columns='without',values=['size','task'],sort=False).round(2).to_string())
print('\n## do tasks whose prompts vary by a similar amount have similar graphs? Spearman over the 10 task pairs, same size')
for v in ('different_token','after_first_difference','most_common_token'):
    o=[]
    for (n,g,a),q in Q[Q.same_size&Q.step.isin([0,1,4000,51000])].groupby(['conf','group','step'],sort=False): p=q.groupby(['t1','t2']).d.mean(); o.append(dict(conf=n,group=g,step=a,r=p.reset_index(drop=True).corr(pd.Series([abs(V.loc[x,v]-V.loc[y,v]) for x,y in p.index]),method='spearman')))
    print(v); print(pd.DataFrame(o).pivot_table(index='conf',columns=['group','step'],values='r',sort=False).round(2).to_string())
print('\n## edges per node, median over sizes'); print(pd.DataFrame(E).set_index('conf').round(2).T.to_string()); print(V[['tokens','different_token','after_first_difference','most_common_token']].loc[T].round(2).T.to_string())
