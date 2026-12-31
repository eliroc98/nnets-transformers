"""How often the set of active vertices changes between consecutive checkpoints, how much of the hub turnover comes from hubs that lost or gained all their edges,
and whether hub sets that differ from the saved ones (all vertices) differ only through ties at the elbow. usage: active_sets.py MAIN WORKERS"""
import sys,numpy as np,pandas as pd; from concurrent.futures import ProcessPoolExecutor
from nnets_transformer.analysis.vertices import active,lowest_similarity,restrict
from nnets_transformer.dashboard import rq; from nnets_transformer.dashboard.repository import Repository
from nnets_transformer.phases import data,hubs as h,graph as g
E=sys.argv[1]+'/exports/full'; C={'global-mean_0.50':('mean/noising/global-valid-position-mean-v1',.5),'position-mean_0.95':('mean/noising/position-aligned-example-mean-v1',.95),'resampled-donor_0.90':('donor/noising/resample',.9)}
def one(a):
    conf,eid,tid,T,task,model=a; R=Repository([E]); c=R.select(eid,'components',tid,columns=['step','component','metric','value','threshold'],threshold=T).drop_duplicates(['step','component','metric']); x=restrict(c,active(c,lowest_similarity(R.select(eid,'edges',tid,columns=['step','source','target','similarity'])))); steps=sorted(c.step.unique()); q=x[x.metric=='in_strength']; on=h.present(q,steps); b,a_=on[1:],on[:-1]; row=dict(conf=conf,task=task,model=model,changed=(a_!=b).any(1).mean(),jaccard=1-((a_&b).sum(1)/np.maximum((a_|b).sum(1),1)).mean(),gained=(b&~a_).sum(1).mean(),lost=(a_&~b).sum(1).mean()); late=np.array(steps[1:])>=1000; row['changed from 1k']=(a_!=b).any(1)[late].mean(); left=tot=0
    for m,z in x.groupby('metric'): H,_=h.members(z,steps,positive=True); d=H[1:]!=H[:-1]; tot+=d.sum(); left+=(d&(on[1:]!=on[:-1])).sum()
    row['hub changes from gaining or losing all edges']=left/max(tot,1); return row
if __name__=='__main__':
    R=Repository([E]); J=[(n,r.export_id,t,T,r.task,r.model.split('/')[-1]) for n,(rep,T) in C.items() for r,t,_ in rq._each_setting(R,rep,lambda e,t:0)]; J.sort(key=lambda j:rq.model_size_key(j[5]),reverse=True)
    with ProcessPoolExecutor(int(sys.argv[2])) as p: d=pd.DataFrame(p.map(one,J))
    d.to_csv(sys.argv[1]+'/artifacts/active-vertices-20261230/active_sets.csv',index=False); print(d.groupby('conf').mean(numeric_only=True).round(3).T.to_string())
