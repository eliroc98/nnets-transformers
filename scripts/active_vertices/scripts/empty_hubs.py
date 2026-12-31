"""For every retained configuration and centrality: how many networks have no hub once zero-valued hubs are dropped, and how many hubs have value 0. Active vertices, elbow rule.
A hub set is empty when the values do not vary (the package's rule) or when only zero-valued hubs are left. Changes no method; counts only.
usage: empty_hubs.py MAIN WORKERS [only: text in 'model__task'] -> empty_hubs.csv (one row per network and centrality)"""
import sys,time,numpy as np,pandas as pd,multiprocessing as mp
from nnets_transformer.dashboard import rq; from nnets_transformer.dashboard.repository import Repository
from nnets_transformer.analysis.vertices import active,lowest_similarity,restrict; from nnets_transformer.analysis.longitudinal import elbow_index
E=sys.argv[1]+'/exports/full'; NAMES={'mean/noising/global-valid-position-mean-v1':('global mean',[round(.35+.05*i,2) for i in range(13)]),'mean/noising/position-aligned-example-mean-v1':('position mean',[.9,.95]),'donor/noising/resample':('resampled donor',[.9,.95])}
def count(v):
    y=np.sort(v[~np.isnan(v)])[::-1]
    if not len(y): return 0,0,0,0
    pos=int((y>1e-15).sum())
    if y[0]-y[-1]<=1e-12*(abs(y[0])+1): return len(y),pos,0,0
    k=elbow_index(y); h=max(1,k+1 if k is not None else 1); return len(y),pos,h,min(h,pos)  # sorted: the zeros come last
def one(a):
    rep,eid,tr,task,model=a; t0=time.time(); R=Repository([E],cache_entries=1); low=lowest_similarity(R.select(eid,'edges',tr,columns=['step','source','target','similarity'])); name,ts=NAMES[rep]; out=[]
    for i in range(0,len(ts),4):
        c=R.select(eid,'components',tr,columns=['step','component','metric','value','threshold'],threshold=ts[i:i+4]).drop_duplicates(['threshold','step','component','metric'])
        assert c.threshold.round(2).nunique()==len(ts[i:i+4]),(a,c.threshold.unique())
        c=restrict(c,active(c,low))
        for (t,m,s),v in c.groupby(['threshold','metric','step'],observed=True).value: out.append((name,round(float(t),2),task,model,m,s,*count(v.to_numpy(float))))
    return f'{model} {task} {name} {time.time()-t0:.0f}s',out
if __name__=='__main__':
    only=sys.argv[3] if sys.argv[3:] else ''; R=Repository([E]); J=[(rep,r.export_id,t,r.task,r.model.split('/')[-1]) for rep in NAMES for r,t,_ in rq._each_setting(R,rep,lambda e,t:0)]
    J=sorted((j for j in J if only in f'{j[4]}__{j[3]}'),key=lambda j:rq.model_size_key(j[4]),reverse=True); print(len(J),'settings',flush=True); L=[]
    with mp.get_context('spawn').Pool(int(sys.argv[2]),maxtasksperchild=8) as p:
        for i,(n,q) in enumerate(p.imap_unordered(one,J,1)): L+=q; print(i+1,n,flush=True)
    X=pd.DataFrame(L,columns='rep threshold task model metric step active positive elbow_hubs positive_hubs'.split()); X.to_csv(sys.argv[1]+f'/artifacts/active-vertices-20261230/empty_hubs{"_"+only if only else ""}.csv',index=False)
    X['empty_now'],X['empty_after']=X.elbow_hubs==0,X.positive_hubs==0; pd.set_option('display.width',250)
    for c in ('empty_now','empty_after'): print(f'\nnetworks with no hub, {c} (count)'); print(X.pivot_table(index=['rep','threshold'],columns='metric',values=c,aggfunc='sum').to_string())
    print('\nshare with no hub after'); print(X.pivot_table(index=['rep','threshold'],columns='metric',values='empty_after').round(4).to_string())
    print('\nnetworks per configuration'); print(X.groupby(['rep','threshold','metric']).size().unstack().iloc[:,0].to_string())
    X['zero']=X.elbow_hubs-X.positive_hubs; g=X.groupby(['rep','threshold','metric'])[['zero','elbow_hubs']].sum(); print('\nzero-valued share of all hubs'); print((g.zero/g.elbow_hubs).unstack().round(4).to_string())
