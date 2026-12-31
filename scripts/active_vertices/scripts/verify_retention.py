"""Independent check of the hub overlaps between and inside phases: own elbow, own hub sets, own Jaccard, from the exported centralities. usage: verify_retention.py MAIN ROOT"""
import sys,itertools,numpy as np,pandas as pd; M,N=sys.argv[1:]
from nnets_transformer.dashboard import rq; from nnets_transformer.dashboard.repository import Repository
from nnets_transformer.analysis.vertices import active,lowest_similarity
R=Repository([M+'/exports/full']); G='mean/noising/global-valid-position-mean-v1'; T=.5; worst=0; n=0
P=pd.read_parquet(N+'/configurations/global-mean_0.50/graph_phases.parquet'); B=pd.read_parquet(N+'/hubs/global-mean_0.50_elbow_between.parquet'); S=pd.read_parquet(N+'/configurations/global-mean_0.50/graph_series.parquet')
def top(v):
    v=v.sort_values(ascending=False,kind='stable'); y=v.to_numpy()
    if len(y)<2 or y[0]-y[-1]<=1e-15: return frozenset()
    x=np.arange(len(y))/(len(y)-1); d=np.abs((y-y[-1])/(y[0]-y[-1])-(1-x)); k=int(d.argmax()); return frozenset(v.index[:k+1][y[:k+1]>1e-15])
J=lambda a,b:len(a&b)/len(a|b)
for r,tr,_ in rq._each_setting(R,G,lambda e,t:0):
    if (r.task,r.model.split('/')[-1]) not in {('ioi','pythia-1b'),('induction','pythia-14m'),('sva','pythia-160m')}: continue
    mo=r.model.split('/')[-1]; b=B[(B.task==r.task)&(B.model==mo)&B.own&(B.j==B.i+1)]; ph=P[(P.task==r.task)&(P.model==mo)].drop_duplicates('phase').sort_values('phase'); s=S[(S.task==r.task)&(S.model==mo)]
    c=R.select(r.export_id,'components',tr,columns=['step','component','metric','value','threshold'],threshold=T); act=lowest_similarity(R.select(r.export_id,'edges',tr,columns=['step','source','target','similarity'])); on=active(c,act); print(r.task,mo,'phase columns',ph.columns.tolist() if n==0 else '')
    from nnets_transformer.analysis.vertices import restrict
    c=restrict(c,on)
    o=sorted(s.step.unique()); steps={k:[v for v in o if q.first_step<=v<q.end_step or (k==len(ph)-1 and v==q.end_step)] for k,(_,q) in enumerate(ph.iterrows())}; print('  checkpoints per phase',[len(v) for v in steps.values()],'saved',ph.checkpoints.tolist())
    for m in b.metric.unique():
        H={t:top(q.dropna(subset=['value']).set_index('component').value) for t,q in c[c.metric==m].groupby('step')}
        for _,x in b[b.metric==m].iterrows():
            a,z=[[H[t] for t in steps[k] if t in H and H[t]] for k in (x.i,x.j)]
            if not a or not z: continue
            v=np.mean([J(p,q) for p in a for q in z]); ins=[np.mean([J(p,q) for p,q in itertools.combinations(g,2)]) if len(g)>1 else np.nan for g in (a,z)]
            n+=1; e=abs(v-x['between']) if np.isfinite(x['between']) else 0; e2=abs(np.mean(ins)-x.inside) if np.isfinite(x.inside) and np.isfinite(ins).all() else 0; worst=max(worst,e,e2)
            if max(e,e2)>1e-6: print('  differs',m,x.a,x.b,round(v,4),round(x['between'],4),np.round(np.mean(ins),4),round(x.inside,4))
print('compared',n,'phase pairs; largest difference',worst)
# are the differences for betweenness ties at the elbow? compare the hub sets of both codes
from nnets_transformer.phases import hubs as h
same=tie=other=0
for r,tr,_ in rq._each_setting(R,G,lambda e,t:0):
    if (r.task,r.model.split('/')[-1]) not in {('ioi','pythia-1b'),('induction','pythia-14m'),('sva','pythia-160m')}: continue
    c=R.select(r.export_id,'components',tr,columns=['step','component','metric','value','threshold'],threshold=T); c=restrict(c,active(c,lowest_similarity(R.select(r.export_id,'edges',tr,columns=['step','source','target','similarity'])))); c=c[c.metric=='betweenness']; st=sorted(c.step.unique()); z,names=h.members(c,st,positive=True)
    for i,t in enumerate(st):
        v=c[c.step==t].dropna(subset=['value']).set_index('component').value; a=top(v); b={names[j] for j in np.flatnonzero(z[i])}
        if a==b: same+=1
        elif len(a)==len(b) and len({round(float(v[x]),12) for x in a^b})==1: tie+=1
        else: other+=1
print('betweenness hub sets: identical',same,'; differ only among tied vertices at the elbow',tie,'; differ otherwise',other)
