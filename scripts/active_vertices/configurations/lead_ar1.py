"""Do graph and score move together, or one before the other, once each series' own AR(1) is removed? Series: way from start to end (lead.py).
Lag k > 0: the graph's shock comes k checkpoints before the score's. `other`: same graph against the score of the other tasks of the model (shared training timing).
Steps from 1000 are evenly spaced; `all` also has the early, closely spaced ones. 95% intervals: whole model sizes drawn again. usage: lead_ar1.py ARTIFACTS CONFIGURATION"""
import sys,numpy as np,pandas as pd
from pathlib import Path
from nnets_transformer.phases.lead import progress
f=Path(sys.argv[1])/'configurations'/sys.argv[2]; w=progress(pd.read_parquet(f/'graph_series.parquet')); D={k:d.reset_index(drop=True) for k,d in w.groupby(['model','task'])}; mods=sorted({k[0] for k in D}); L=range(-4,5); rng=np.random.default_rng(0); B=rng.integers(0,len(mods),(2000,len(mods)))
def ar(x):
    a,b=x[:-1],x[1:]; s=np.cov(a,b); phi=s[0,1]/s[0,0] if s[0,0]>0 else 0; e=b-phi*a; return e-e.mean(),phi
def cc(g,y,k,rank):
    a,b=(g[:len(g)-k],y[k:]) if k>=0 else (g[-k:],y[:k]); a,b=(pd.Series(v).rank().to_numpy() for v in (a,b)) if rank else (a,b); return np.corrcoef(a,b)[0,1] if a.std()>0 and b.std()>0 else np.nan
def gain(y,x):
    """does yesterday's x add to an AR(1) of y? standardized coefficient"""
    z=lambda v:(v-v.mean())/v.std() if v.std()>0 else v*0; return np.linalg.lstsq(np.column_stack([z(y[:-1]),z(x[:-1])]),z(y[1:]),rcond=None)[0][1]
def ci(m): m=np.asarray(m,float); q=np.nanquantile(np.nanmean(m[B],1),[.025,.975]); return f'{np.nanmean(m):+.2f} [{q[0]:+.2f},{q[1]:+.2f}]'
print('#####',sys.argv[2])
for name,a,b in (('all',0,1e9),('1k-20k',1000,20000),('from 1k',1000,1e9),('from 20k',20000,1e9)):
    E={}; raw=[]; G=[]
    for k,d in D.items(): q=d[d.step.between(a,b)]; E[k]=(ar(q.graph.to_numpy())[0],ar(q.way.to_numpy())[0]); raw.append((k[0],np.corrcoef(q.graph,q.way)[0,1])); G.append((k[0],gain(q.way.to_numpy(),q.graph.to_numpy()),gain(q.graph.to_numpy(),q.way.to_numpy())))
    by=lambda rows,i=1:[np.nanmean([r[i] for r in rows if r[0]==m]) for m in mods]
    print(f'\n{name}: levels r {ci(by(raw))} | past graph -> score {ci(by(G))}, past score -> graph {ci(by(G,2))}')
    for rank in (False,True):
        for who in ('own','other'):
            o=[]
            for k in L:
                r=[(m,np.nanmean([cc(E[m,t][0],E[m,u][1],k,rank) for u in {z[1] for z in D if z[0]==m} if (u==t)==(who=='own')])) for m,t in D]; o.append(ci(by(r)))
            print(f'  {"rank" if rank else "Pearson":8}{who:6}',' '.join(f'{k:+d}:{v}' for k,v in zip(L,o)))
