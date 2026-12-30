"""Do the treated phases survive other choices, resampled noise and other scores? usage: check.py MAIN PART(method|noise|scores)"""
import json,sys,zlib,numpy as np,pandas as pd,multiprocessing as mp
from nnets_transformer.phases import data
from folders import results,robustness
from nnets_transformer.phases.rule import *
M=sys.argv[1]; PART=sys.argv[2]; O=results(M)+'/'; robustness(M); C={(c['task'],c['model']):c for c in json.load(open(O+'cuts.json'))}; NEAR=3
def hits(cuts,b): return [any(c['first']-NEAR<=k<=c['end']+NEAR for k in b) for c in cuts]
def used(c): return [k for k in c['transitions'] if k['kind']!='merged']
def rows(key,variant,b,steps):
    c=C[key]; u=used(c); allc=c['transitions']; h=hits(u,b); extra=[k for k in b if not any(q['first']-NEAR<=k<=q['end']+NEAR for q in allc)]
    return [dict(task=key[0],model=key[1],variant=variant,at=q['at'],step=int(steps[q['at']]),kind=q['kind'],found=x) for q,x in zip(u,h)],dict(task=key[0],model=key[1],variant=variant,cuts=len(b),extra=len(extra))
def treated(y,seed=0,keep=.9,draws=40,firm=.8):
    b=find_bends(y); r=np.random.default_rng(seed); A=[]
    for _ in range(draws): k=np.sort(r.choice(len(y),int(keep*len(y)),replace=False)); A.append([int(k[i]) for i in find_bends(y[k],shortest=SHORTEST-1)])
    return [q for q in transitions(b,A,firm)]
def job(s):
    key=(s['task'],s['model']); f=s['frame']; st=f.step.to_numpy(); y=f.score.to_numpy(); o=[]
    if PART=='method':
        V={'price 2':dict(price=2),'price 4':dict(price=4),'shortest phase 2':dict(shortest=2),'shortest phase 5':dict(shortest=5),'dips kept':dict(dips=True),'time in steps':dict(time=st)}
        o=[rows(key,v,find_bends(y,**k),st) for v,k in V.items()]; m=st<=100000; a,b=rows(key,'stop at step 100k',find_bends(y[m]),st); o.append(([q for q in a if q['step']<=90000],b)); e=np.r_[np.flatnonzero(st<1000),np.flatnonzero(st>=1000)[::2]]; o.append(rows(key,'every other checkpoint',[int(e[k]) for k in find_bends(y[e])],st))
        for v,k in {'other random refits':dict(seed=1),'refits on 80%':dict(keep=.8)}.items(): q=treated(y,**k); w=[x for x in q if x['kind']!='merged']; a,_=rows(key,v,[i for x in w for i in range(x['first'],x['end']+1)],st); u=C[key]['transitions']; o.append((a,dict(task=key[0],model=key[1],variant=v,cuts=len(w),extra=sum(not any(x['first']<=c['end']+NEAR and x['end']>=c['first']-NEAR for c in u) for x in w))))
    elif PART=='noise':
        c=C[key]; b=[q['at'] for q in c['cuts']]; z=without_dips(y); line=describe(y,b)[1]; e=y-line; r=np.random.default_rng(zlib.crc32(repr(key).encode())); n=len(y)
        for d in range(20):
            g=(np.arange(n)+r.integers(8))//8; o.append(rows(key,f'noise {d}',find_bends(line+e*r.choice([-1,1],n//8+2)[g]),st))
    return o
def other(a):
    key,score,st,y,full=a; f=find_bends(y) if len(y)>=30 and np.std(y)>1e-12 else []; return rows(key,score,[int(np.searchsorted(full,st[k])) for k in f],full)
if __name__=='__main__':
    B=data.load(M+'/exports/full'); 
    with mp.Pool(5) as p:
        if PART=='scores':
            base={(s['task'],s['model']):s['frame'] for s in B}; J=[]
            for sc in ('margin','accuracy'):
                for s in data.load(M+'/exports/full',score=sc):
                    k=(s['task'],s['model']); J.append((k,sc,s['frame'].step.to_numpy(),s['frame'].score.to_numpy(),base[k].step.to_numpy()))
            Q=p.map(other,J,2)
            for t in (.7,.95):
                q=data.load(M+'/exports/full',threshold=t); print('P(correct) identical at threshold',t,all(np.array_equal(s['frame'].score,base[s['task'],s['model']].score) for s in q))
            q=data.load(M+'/exports/full',replacement='donor/noising/resample'); print('identical with donor/resample:',len(q),all(len(s['frame'])==len(base[s['task'],s['model']]) and np.allclose(s['frame'].score,base[s['task'],s['model']].score,atol=1e-6) for s in q))
            print('checkpoints missing',{sc:[(j[0],len(j[4])-len(j[2])) for j in J if j[1]==sc and len(j[4])!=len(j[2])][:12] for sc in ('margin','accuracy')},'settings',{sc:sum(j[1]==sc for j in J) for sc in ('margin','accuracy')})
            ch=[dict(kind=q['kind'],early=int(base[k].step[q['at']])<=8000,hit=any(q['first']-NEAR<=z['at']<=q['end']+NEAR for z in used(C[t,k[1]]))) for k,c in C.items() for q in used(c) for t in {a for a,_ in C} if t!=k[0]]; print('chance: hit by the cuts of another task of the model'); print(pd.DataFrame(ch).groupby(['kind','early']).hit.agg(['mean','size']).round(2))
            print({k:np.mean([j[3].std()<1e-12 for j in J if j[1]==k]) for k in ('margin','accuracy')})
        else: Q=[x for r in p.map(job,B,1) for x in r]
    D=pd.DataFrame([x for a,_ in Q for x in a]); E=pd.DataFrame([b for _,b in Q]); D['early']=np.where(D.step<=8000,'to 8k','after'); D.to_csv(O+f'robustness/{PART}.csv',index=False)
    if PART=='noise': D['variant']=E['variant']='noise resampled'
    # chance: the variant's cuts of the same model for another task
    G={}
    for a,b in Q: 
        pass
    print(D.groupby(['variant','kind','early'],sort=False).found.mean().unstack(['kind','early']).round(2).assign(all=D.groupby('variant').found.mean().round(2),extra_per_setting=E.groupby('variant').extra.mean().round(2)).to_string())
    w=D.groupby(['task','model','at','step','kind']).found.agg(['mean','size']).reset_index(); print('found in every variant',(w['mean']==1).sum(),'of',len(w),'; below half:'); print(w[w['mean']<.5].to_string()) if PART!='scores' else print((w['mean']==0).sum(),'in neither score'); 
    if PART=='scores': print(D.groupby(['task','variant']).found.mean().unstack().round(2))
