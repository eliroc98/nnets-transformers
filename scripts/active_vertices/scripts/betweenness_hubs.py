"""Composition of betweenness hubs, which graph_series no longer contains: one row per row of graph_series, missing where a network has no component with positive betweenness.
Also counts the networks with betweenness hubs by phase. usage: betweenness_hubs.py ROOT NAME REPLACEMENT THRESHOLD -> configurations/NAME/betweenness_hubs.parquet"""
import sys,glob,pickle,numpy as np,pandas as pd; from pathlib import Path; from nnets_transformer.phases.graph import KINDS
R,NAME,REP,T=Path(sys.argv[1]),sys.argv[2],sys.argv[3],float(sys.argv[4]); f=R/'configurations'/NAME; TY=['attn.q','attn.rot_q','attn.k','attn.rot_k','attn.v','attn.z','mlp.post']; X={}
for p in glob.glob(str(R/'inputs/active_positive/*.pkl')):
    d=pickle.load(open(p,'rb'))
    if d['rep']==REP: X[d['task'],d['model'].split('/')[-1]]=next(v['X'] for t,v in d['D'].items() if abs(t-T)<1e-9)
s=pd.read_parquet(f/'graph_series.parquet',columns=['task','model','step']); c=pd.read_parquet(f/'graph_checkpoints.parquet').reset_index(drop=True); s=s.reset_index(drop=True); assert (s.step==c.step).all() and (s.task==c.task).all() and (s.model==c.model).all(); L=[]
for k,q in s.groupby(['task','model'],sort=False):
    x=X[k]; at=[v for v in x if v.startswith('hub comp: betweenness/')]; assert not any('embed' in v and x[v].max()>0 for v in at),k; z=x[at].loc[q.step]; some=z.sum(axis=1,min_count=1).to_numpy(); assert np.isnan(some).any() or np.allclose(some,1)
    L.append(pd.DataFrame({f'hub comp: betweenness/{t}':np.where(np.isfinite(some),np.nan_to_num(z.get(f'hub comp: betweenness/{t}',pd.Series(0.,z.index)).to_numpy(float)),np.nan) for t in TY},index=q.index))
b=pd.concat(L).loc[s.index]; b.to_parquet(f/'betweenness_hubs.parquet',index=False); has=b.iloc[:,0].notna(); assert np.allclose(b[has].sum(axis=1),1)
g=pd.DataFrame(dict(has=has,kind=c.kind.where(c.kind.isin(KINDS),'between phases'),k=s.task+s.model)); print('####',NAME,'networks with betweenness hubs',int(has.sum()),'of',len(has),round(has.mean(),3))
print(pd.DataFrame({'networks':g.groupby('kind').size(),'with hubs':g.groupby('kind').has.sum(),'share':g.groupby('kind').has.mean().round(3),'settings':g.groupby('kind').k.nunique(),'settings with hubs in at least one network':g[g.has].groupby('kind').k.nunique()}).reindex([*KINDS,'between phases']).to_string())
