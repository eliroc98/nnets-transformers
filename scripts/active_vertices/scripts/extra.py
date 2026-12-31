"""Numbers of the paper text that no other script prints. usage: extra.py MAIN ROOT (a results folder with configurations/ and hubs/)"""
import sys,numpy as np,pandas as pd; from pathlib import Path
from nnets_transformer.dashboard import rq
M,R=Path(sys.argv[1]),Path(sys.argv[2]); C=['global-mean_0.85' if any(w in sys.argv[2] for w in ('check_all','phases-first')) else 'global-mean_0.50','position-mean_0.95','resampled-donor_0.95' if any(w in sys.argv[2] for w in ('check_all','phases-first')) else 'resampled-donor_0.90']; pd.set_option('display.width',220)
from nnets_transformer.dashboard.repository import Repository
rep=Repository([str(M/'exports/full')]); fr=rq.latest_full_exports(rep); n={}; pairs={}
for r in fr[fr.task=='ioi'].itertuples():
    m=r.model.split('/')[-1]; L=len(rep.select(r.export_id,'trajectory_features',rq._replacements(rep,r.export_id)['donor/noising/resample'],columns=['step','num_nodes','num_edges','admissible_density','threshold'],threshold=float(C[2][-4:])).query('num_edges>0')); q=rep.select(r.export_id,'trajectory_features',rq._replacements(rep,r.export_id)['mean/noising/global-valid-position-mean-v1'],columns=['step','num_nodes','num_edges','admissible_density'],threshold=float(C[0][-4:])); n[m]=int(q.num_nodes.iloc[0]); q=q[q.num_edges>0]; pairs[m]=float((q.num_edges/q.admissible_density).median())
order=sorted(n,key=rq.model_size_key); n=pd.Series(n)[order]; print('components',n.to_dict())
for c in C:
    s=pd.read_parquet(R/'configurations'/c/'graph_series.parquet').reset_index(drop=True); own=R/'configurations'/c/'betweenness_hubs.parquet'; s=s.join(pd.read_parquet(own)) if own.exists() else s; k=pd.read_parquet(R/'configurations'/c/'graph_checkpoints.parquet'); print('\n####',c); s['n']=s.model.map(n)
    print('share of active vertices, mean',round(s.node_fraction.mean(),3),'lowest',round(s.node_fraction.min(),3),'by size',s.groupby('model').node_fraction.mean()[order].round(3).to_dict(),'by step',s[s.step.isin([0,64,512,1000,5000,20000,100000])].groupby('step').node_fraction.mean().round(2).to_dict())
    e=s[s.step<=8].groupby('model').edges_per_node.mean()[order]; print('edges per vertex, steps 0 to 8',e.round(2).to_dict())
    if c==C[0]:
        q=s[s.step<=8]; print('share of admissible pairs, steps 0 to 8 (does not depend on the vertices)',{m:round(float(q[q.model==m].edges_per_node.mul(q[q.model==m].n if 'all' in str(R) or 'first' in str(R) else q[q.model==m].n*q[q.model==m].node_fraction).mean()/pairs[m]),3) for m in order})
    f=R/f'hubs/{c}_elbow_final.parquet'
    if f.exists():
        h=pd.read_parquet(f); h['n']=h.model.map(n); a=s.set_index(['task','model','step']).node_fraction; h['k']=h.n*a.loc[pd.MultiIndex.from_frame(h[['task','model','step']])].to_numpy()
        for m in ('in_strength','out_strength'): z=h[(h.metric==m)&(h.step==0)]; print(f'step 0, {m} hubs: share of all components',(z.hubs/z.n).groupby(z.model).mean()[order].round(2).to_dict(),'\n   share of active ones',(z.hubs/z.k).groupby(z.model).mean()[order].round(2).to_dict())
        print('mean hubs per network by size',h.groupby('model').hubs.mean()[order].round(1).to_dict())
    kind=k.kind.to_numpy(); s0=s[kind=='Start']; lat=s[np.isin(kind,['Slow rise','Plateau'])]
    for t,cols in (('start',['betweenness/attn.v','betweenness/attn.z','pagerank/attn.z']),):
        for w in cols: print(t,w,s0.groupby(['model','task'])[f'hub comp: {w}'].mean().groupby('model').mean()[order].round(2).to_dict())
    print('step 0 pagerank/attn.z',s[s.step==0].groupby('model')['hub comp: pagerank/attn.z'].mean()[order].round(2).to_dict()); print('slow rise and plateau in_strength/attn.z',lat.groupby(['model','task'])['hub comp: in_strength/attn.z'].mean().groupby('model').mean()[order].round(2).to_dict())
