"""How often the elbow rule takes a component whose centrality is 0 as a hub, over active vertices. When few components have a positive value, the elbow (the point farthest from the straight line)
falls on the first zero, and the rule includes it; ties follow the component order. usage: zero_hubs.py MAIN WORKERS -> zero_hubs.csv"""
import sys,pandas as pd,numpy as np,multiprocessing as mp
from nnets_transformer.dashboard import rq; from nnets_transformer.dashboard.repository import Repository
from nnets_transformer.analysis.vertices import active,lowest_similarity,restrict; from nnets_transformer.analysis.longitudinal import hub_set
from nnets_transformer.phases import hubs as h
E=sys.argv[1]+'/exports/full'; G,P,D='mean/noising/global-valid-position-mean-v1','mean/noising/position-aligned-example-mean-v1','donor/noising/resample'
C=[('global-mean_0.65',G,.65),('position-mean_0.95',P,.95),('resampled-donor_0.90',D,.9),('global-mean_0.85',G,.85)]
def one(a):
    rep,eid,tr,task,model=a; R=Repository([E]); low=lowest_similarity(R.select(eid,'edges',tr,columns=['step','source','target','similarity'])); out=[]
    for name,r_,T in C:
        if r_!=rep: continue
        c=R.select(eid,'components',tr,columns=['step','component','metric','value','threshold'],threshold=T).drop_duplicates(['step','component','metric']); c=restrict(c,active(c,low))
        for (m,s),q in c.dropna(subset=['value']).groupby(['metric','step']):
            v=q.set_index('component').value; k=list(hub_set(v,h.ELBOW_QUANTILE)); z=v[k]<=1e-15; out.append((name,task,model,m,s,len(v),int((v>1e-15).sum()),len(k),int(z.sum()),any('embed' in x for x in z.index[z])))
    return out
if __name__=='__main__':
    R=Repository([E]); J=[(rep,r.export_id,t,r.task,r.model.split('/')[-1]) for rep in (G,P,D) for r,t,_ in rq._each_setting(R,rep,lambda e,t:0)]; J.sort(key=lambda j:rq.model_size_key(j[4]),reverse=True)
    with mp.get_context('spawn').Pool(int(sys.argv[2])) as p: X=pd.DataFrame([r for q in p.imap_unordered(one,J,1) for r in q],columns='conf task model metric step active positive hubs zero embed_zero'.split())
    X.to_csv(sys.argv[1]+'/artifacts/active-vertices-20261230/zero_hubs.csv',index=False); g=X.groupby(['metric','conf']); pd.set_option('display.width',200)
    print(pd.DataFrame({'networks without hubs':g.hubs.apply(lambda v:(v==0).mean()),'hub sets with a zero-valued hub':X[X.hubs>0].groupby(['metric','conf']).zero.apply(lambda v:(v>0).mean()),'zero-valued share of all hubs':g.zero.sum()/g.hubs.sum(),'mean over hub sets':X[X.hubs>0].assign(f=lambda d:d.zero/d.hubs).groupby(['metric','conf']).f.mean(),'zero-valued hub is the embedding':g.embed_zero.mean(),'median components with a positive value':g.positive.median(),'median hubs':g.hubs.median()}).round(3).to_string())
