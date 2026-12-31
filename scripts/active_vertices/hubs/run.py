"""Hub identity in every setting of one configuration. usage: run.py MAIN NAME REPLACEMENT THRESHOLD [95th]; without 95th the elbow rule is used and files end in _elbow"""
import sys,itertools,numpy as np,pandas as pd,multiprocessing as mp
from pathlib import Path
from nnets_transformer.dashboard import rq
from nnets_transformer.dashboard.repository import Repository
from nnets_transformer.phases import data,graph as g,hubs as h; from nnets_transformer.analysis.vertices import active,lowest_similarity,restrict
M,NAME,REP,T=sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4]); Q95=sys.argv[5:]==['95th']; NAME+='' if Q95 else '_elbow'; O=Path(M)/'artifacts/active-vertices-20261230'; E=M+'/exports/full'
def read(a):
    e,tr,task,model,steps=a; c=Repository([E]).select(e,'components',tr,columns=['step','component','metric','value','threshold'],threshold=T).drop_duplicates(['step','component','metric']); c=restrict(c,active(c,lowest_similarity(Repository([E]).select(e,'edges',tr,columns=['step','source','target','similarity'])))); return (task,model),{m:(*h.members(q.drop_duplicates(['step','component']),steps,*([.95] if Q95 else [h.ELBOW_QUANTILE]),positive=True),h.present(q,steps)) for m,q in c.groupby('metric')}
def one(a):
    k,H,ph,lab,others,steps=a; rng=np.random.default_rng(0); B=[];F=[];D=[]
    for m,(x,names,on) in H.items():
        s=[h.site(c) for c in names]; ty=np.array([v[1] for v in s]); ly=np.array([v[0] for v in s]); deep=ly.max()
        for own_,(p,l) in [(True,(ph,lab))]+[(False,o) for o in others]: B+=[dict(r,own=own_) for r in h.between(x,ty,p,l,rng,on)]; 
        f,c,n=h.final(x,ty,on); kind=np.array(['']*len(x),object)
        for (u,v),q in zip(ph,lab): kind[g.own(u,v,len(x)-1)]=q
        F+=[dict(metric=m,step=st,kind=q,found=y,chance=z,finals=n,hubs=int(w)) for st,q,y,z,w in zip(steps,kind,f,c,x.sum(1))]
        for i_,((u,v),q) in enumerate(zip(ph,lab)):
            z=x[g.own(u,v,len(x)-1)]; some=z.any(1)
            if not some.any(): continue  # no hubs in this phase
            w=z[some].mean(0); here=on[g.own(u,v,len(x)-1)][some].mean(0)
            D+=[dict(metric=m,kind=q,phase=i_,type=ty[i],layer=ly[i],depth=ly[i]/max(deep,1),share=w[i],active=here[i],component=names[i]) for i in np.flatnonzero(here>0)]
        for r in B:
            r.setdefault('metric',m)
    return [dict(r,task=k[0],model=k[1]) for r in B],[dict(r,task=k[0],model=k[1]) for r in F],[dict(r,task=k[0],model=k[1]) for r in D]
def tasks_(a):
    """same model, same checkpoint: overlap of the hubs of two tasks; chance: layers shuffled within types; inside: same task, next checkpoint"""
    model,Hs,kinds=a; rng=np.random.default_rng(1); R=[]
    for (t,x),(u,y) in itertools.combinations(Hs.items(),2):
        for m in x:
            (a_,n1,_),(b_,n2,on)=x[m],y[m]; assert n1==n2; ty=np.array([h.site(c)[1] for c in n1]); L=min(len(a_),len(b_)); assert L==len(a_)==len(b_)
            d=np.diagonal(h.jaccard(a_,b_)); q=np.nanmean([np.diagonal(h.jaccard(a_,h.moved(b_,ty,rng,on))) for _ in range(20)],0); nx=np.nanmean([np.diagonal(h.jaccard(z[1:],z[:-1])) for z in (a_,b_)],0); nx=np.r_[nx,np.nan]
            for w in (t,u): R.append(pd.DataFrame(dict(model=model,task=w,other=u if w==t else t,metric=m,kind=kinds[w],same=d,chance=q,next=nx)).groupby(['model','task','other','metric','kind'])[['same','chance','next']].mean().reset_index())
    return pd.concat(R)
if __name__=='__main__':
    S={(s['task'],s['model']):s['frame'] for s in data.load(E)}; P=g.all_phases(O); K={k:g.kinds(S[k].score.to_numpy(),P[k][0]) for k in S}; rep=Repository([E]); J=[]
    for row,tr,_ in rq._each_setting(rep,REP,lambda e,t:0):
        k=row.task,row.model.split('/')[-1]
        if k in S: J.append((row.export_id,tr,*k,S[k].step.tolist()))
    J.sort(key=lambda j:rq.model_size_key(j[3]),reverse=True); print(len(J),'settings',flush=True)
    with mp.get_context('spawn').Pool(3) as p: H=dict(p.imap_unordered(read,J,1))
    mods={m:[t for t,k in H if k==m] for m in dict.fromkeys(m for _,m in H)}; Q=[(k,H[k],P[k][0],K[k],[(P[t,k[1]][0],K[t,k[1]]) for t in mods[k[1]] if t!=k[0]],S[k].step.tolist()) for k in H]
    def ks(k):
        z=np.array(['']*len(S[k]),object)
        for (u,v),q in zip(P[k][0],K[k]): z[g.own(u,v,len(z)-1)]=q
        return z
    with mp.get_context('fork').Pool(3) as p: R=p.map(one,Q,1); X=p.map(tasks_,[(m,{t:H[t,m] for t in sorted(ts)},{t:ks((t,m)) for t in ts}) for m,ts in mods.items()],1)
    for i,n in enumerate(('between','final','where')): pd.DataFrame([r for q in R for r in q[i]]).to_parquet(O/f'hubs/{NAME}_{n}.parquet',index=False)
    pd.concat(X).to_parquet(O/f'hubs/{NAME}_tasks.parquet',index=False); print('done',flush=True)
