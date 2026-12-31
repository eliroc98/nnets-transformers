"""Do the statements about the graph hold in each of the four configurations? `old` is the one used before (global mean, .9). Phases are the same.
usage: compare.py MAIN"""
import sys,os,io,json,contextlib,numpy as np,pandas as pd
from pathlib import Path
M=sys.argv[1]; H=Path(__file__).resolve().parent; O=H.parent; pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',200); pd.set_option('display.max_colwidth',60)
from nnets_transformer.phases.graph import GROUPS,KINDS,block
from nnets_transformer.phases.between_page import transitions,counted,progression,USUAL
sys.path.insert(0,str(O/'step3')); sys.argv=[sys.argv[0],M,'none']
from all_metrics import *
O=H.parent; M=Path(M); ORDER=['global-mean_0.50','position-mean_0.95','resampled-donor_0.90']; C={n:H/n for n in ORDER if (H/n/'graph_similarity.json').exists()}
S_,_=load(); near={}; U=None
print('## 1. mean distance between settings, all metrics and topology (lower = more alike), divided by that of two random phases')
R=[]
for n,f in C.items():
    s=json.loads((f/'graph_similarity.json').read_text())
    for g in GROUPS[:2]+GROUPS[3:]:
        for k in KINDS:
            if k in s[g]: v=s[g][k]; q=s[g]['any two']; R.append(dict(group=g,kind=k,conf=n,size=v['same_size']/q,task=v['same_task']/q,neither=v['neither']/q,p_task=v['p_task']))
R=pd.DataFrame(R); R['task effect']=R.neither-R.task; R['size effect']=R.neither-R['size']; R.to_csv(H/'similarity.csv',index=False)
for g in R.group.unique(): print(g); print(R[R.group==g].pivot(index='kind',columns='conf',values=['size effect','task effect','p_task'])[[(a,c) for a in ('size effect','task effect','p_task') for c in C]].reindex(KINDS).round(3).to_string())
print('\n## 2. extra difference between kinds of phase over what settings differ inside a kind; `swapped`: phases of another task')
B=[]
for n,f in C.items():
    d=pd.read_parquet(f/'graph_between.parquet'); q=json.loads((f/'graph_similarity.json').read_text())['All metrics']['any two']; d=d[(d.group=='All metrics')&d.over.isin(['both','tasks'])&(d.a!=d.b)]; d=d.assign(over=d.over).groupby(['over','a','b'])[['extra','swapped']].mean()/q; B.append(d.assign(conf=n).reset_index())
B=pd.concat(B); print(B[B.over=='both'].pivot_table(index=['a','b'],columns='conf',values=['extra','swapped'],sort=False).round(2).to_string())
print('\n## 3. common clear changes at the usual steps (share of settings, + up, - down); common = at least half in at least one configuration')
P=pd.read_parquet(O/'graph_phases.parquet',columns=['task','model','phase','kind']); follows,pairs=progression(P); usual=[p for p in pairs if follows.get(p,0)>=USUAL]; X=[]
for n,f in C.items():
    c=transitions(pd.read_parquet(f/'graph_changes.parquet'),pd.read_parquet(f/'graph_phases.parquet',columns=['task','model','phase','kind']))
    for form in ('level','spread','drift'): X.append(counted(c,form).reset_index().assign(conf=n,form=form))
X=pd.concat(X); X=X[np.array([(a,b) in usual for a,b in zip(X.a,X.b)])&(X.of>=5).to_numpy()]; X['share']=np.where(X.up>=X.down,X.up,-X.down)/X.of; X['common']=X.share.abs()>=.5; X.to_csv(H/'changes.csv',index=False); L=X[(X.form=='level')]
main=[c for c in C if c!='old']; T=L.pivot_table(index=['a','b','metric'],columns='conf',values='share',sort=False)[[*C]]; T=T[(T[main].abs()>=.5).any(axis=1)]; T['same way']=(np.sign(T[main]).eq(np.sign(T[main].sum(axis=1)),axis=0)).sum(axis=1); T['common in']=(T[main].abs()>=.5).sum(axis=1); T['reversed']=((T[main]>=.5).any(axis=1)&(T[main]<=-.5).any(axis=1))
for u in usual: q=T.loc[u] if u in T.index.droplevel(2) else None; print('\n',u,follows[u]); print(q.sort_values('common in',ascending=False).round(2).to_string() if q is not None else 'none')
print('common in all three',(T['common in']==3).sum(),'in one only',(T['common in']==1).sum(),'reversed',T.reversed.sum(),'of',len(T))
for form in ('spread','drift'): q=X[(X.form==form)&X.common]; print(form,'common:',q.groupby('conf').size().to_dict())
print('\n## 4. progress of graph and score from start (0) to end (1) at the first fast-rise checkpoint')
for n,f in C.items():
    s=pd.read_parquet(f/'graph_series.parquet').reset_index(drop=True); h=pd.read_parquet(f/'graph_phases.parquet').drop_duplicates(['task','model','phase']); names=[c for c in s if c not in('step','score','task','model')]; Z=s[names].to_numpy(float); sd=Z.std(0); Z=Z[:,sd>1e-12]; keep=[a for a,b in zip(names,sd>1e-12) if b]; Z=(Z-Z.mean(0))/Z.std(0); F=[]
    for (t,m),q in s.groupby(['task','model'],sort=False):
        r=h[(h.task==t)&(h.model==m)&(h.kind=='Fast rise')]
        if not len(r): continue
        i=int(r['first'].iloc[0]); o=[]
        for w in (Z[q.index],Z[q.index][:,[block(k)!='Hub turnover' for k in keep]],q.score.to_numpy()[:,None]): a,b=w[:5].mean(0),w[-20:].mean(0); d=b-a; o.append(((w-a)@d/(d@d))[i])
        F.append(o)
    F=np.array(F); print(n,len(names),'metrics; graph, without hub turnover, score:',np.median(F,0).round(2),'graph ahead in',(F[:,1]>F[:,2]).sum(),'of',len(F))
print('\n## 5. does a metric follow the learning of its own task? (against graphs of another task of the same model)')
for n,f in C.items():
    s=pd.read_parquet(f/'graph_series.parquet'); names=[c for c in s if c not in('step','score','task','model')]; G={k:q.set_index('step')[names].loc[S_[k].step.to_numpy()].reset_index(drop=True) for k,q in s.groupby(['task','model'])}; names=[v for v in names if any(G[k][v].std()>1e-12 for k in G)]; G={k:v[names] for k,v in G.items()}; Q=changes(build(S_,G,False)[0],TASKS)
    for when,fn in (('all',lambda r:True),('before 8k',lambda r:r[1]<EARLY),('after 8k',lambda r:r[1]>=EARLY)): q=[r for r in Q if fn(r)]; a=full(q); print(n,when,len(q),'whole set p',round(a['omni'],3),'passing corrected',[(names[i],round(float(a['r'][i]),2)) for i in np.flatnonzero(a['p_all']<=.05)])
