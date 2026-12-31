"""Numbers of RQ3 for the paper. usage: rq3_numbers.py ARTIFACTS"""
import sys,json,numpy as np,pandas as pd
from pathlib import Path
from nnets_transformer.phases.graph import GROUPS,KINDS,block
from nnets_transformer.phases.between import principal
from nnets_transformer.phases.between_page import transitions,counted,progression,USUAL
O=Path(sys.argv[1]); C=['global-mean_0.50','position-mean_0.95','resampled-donor_0.90']; pd.set_option('display.width',240); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',300)
for n in C:
    f=O/'configurations'/n; sim=json.loads((f/'graph_similarity.json').read_text()); b=pd.read_parquet(f/'graph_between.parquet'); u=sim['All metrics']['any two']; print('\n########',n)
    d=b[(b.group=='All metrics')&(b.over=='both')]; print('distance / random\n',(d.set_index(['a','b']).distance.unstack().loc[KINDS,KINDS]/u).round(2).to_string()); e=d[d.a.map(KINDS.index)<d.b.map(KINDS.index)].assign(**{c:lambda v,c=c:v[c]/u for c in('extra','low','high','swapped')}); print(e[['a','b','extra','low','high','swapped']].round(2).to_string(index=False))
    s=pd.read_parquet(f/'graph_checkpoints.parquet'); x=pd.read_parquet(f/'graph_series.parquet'); names=[c for c in x if c not in('step','score','task','model')]; place,share,w=principal(x[names].to_numpy(float)); part=lambda c,by:pd.Series(c).groupby(by.to_numpy()).transform('mean').var()/np.var(c,ddof=1)
    print('all checkpoints: share',np.round(share[:4],2),{k:[round(float(part(place[:,i],s[v])),2) for i in range(3)] for k,v in (('phase','kind'),('size','model'),('task','task'))})
    r=[]
    for (t,m),q in x.groupby(['task','model']):
        p2,s2,_=principal(q[names].to_numpy(float)); k=s.loc[q.index,'kind']; r.append((s2[0],pd.Series(p2[:,0]).groupby(k.to_numpy()).transform('mean').var()/np.var(p2[:,0],ddof=1)))
    print('one setting at a time, medians: share of component 1, explained by phase',np.median(r,0).round(2))
    q=b[~b.group.isin(GROUPS)&(b.over=='both')&(b.a!=b.b)]; tot=q.assign(part=q.group.map(block)).groupby(['a','b','part']).extra.sum().unstack(); print('share of the difference by category\n',(tot.div(tot.sum(axis=1),axis=0)).loc[[('Start','Fast rise'),('Fast rise','Slow rise'),('Fast rise','Plateau')]].round(2).to_string())
    for g in ('All metrics','Topology','Hub turnover','Hub composition'):
        q=sim[g]; print(g,{k:tuple(round(q[k][z]/q['any two'],2) for z in('same_size','same_task','neither'))+(round(q[k]['p_size'],3),round(q[k]['p_task'],3)) for k in KINDS if k in q},'size,task,neither,p,p')
n=C[0]; f=O/'configurations'/n; b=pd.read_parquet(f/'graph_between.parquet'); u=json.loads((f/'graph_similarity.json').read_text())['All metrics']['any two']; q=b[~b.group.isin(GROUPS)&(b.over=='both')]
for a_,b_ in (('Start','Fast rise'),('Fast rise','Slow rise'),('Slow rise','Plateau')): z=q[(q.a==a_)&(q.b==b_)].sort_values('extra',ascending=False).head(9); print('\n',a_,b_); print(z.assign(e=z.extra/u,s=z['shift']/u)[['group','e','s','low','high']].round(2).to_string(index=False))
P=pd.read_parquet(O/'graph_phases.parquet',columns=['task','model','phase','kind']); follows,pairs=progression(P); usual=[p for p in pairs if follows.get(p,0)>=USUAL]; X=[]
for n in C:
    f=O/'configurations'/n; c=transitions(pd.read_parquet(f/'graph_changes.parquet'),pd.read_parquet(f/'graph_phases.parquet',columns=['task','model','phase','kind'])); 
    for form in('level','spread'): X.append(counted(c,form).reset_index().assign(conf=n,form=form))
    z=c.groupby(['task','model','phase'])['level'].agg(lambda v:(v!=0).sum()); print(n,'clear level changes per phase change: median',z.median(),'quartiles',z.quantile([.25,.75]).tolist())
X=pd.concat(X); X['net']=np.where(X.up>=X.down,X.up,-X.down)
for form in('level','spread'):
    for st in usual:
        z=X[(X.form==form)&(X.a==st[0])&(X.b==st[1])]; t=z.assign(cell=z.up.astype(str)+'↑'+z.down.astype(str)+'↓/'+z.of.astype(str)).pivot(index='metric',columns='conf',values='cell')[C]; s=z[z.conf==C[0]].assign(sh=lambda v:v.net.abs()/v.of.where(v.of>=5)).set_index('metric').sh.sort_values(ascending=False); s=s[s>=.4]; print('\n',form,st,follows[st]); print(t.loc[s.index[:12]].to_string())
