"""Do the cuts of flat simulated curves whose residual variance varies as in real curves follow that variance?
The curves of choose.py ("Flat", noise "as in real curves"), found again with the same seeds and the original penalty.
usage: varying_variance.py MAIN   (needs src on PYTHONPATH)"""
import sys,numpy as np,pandas as pd
import choose as K; B=K.B
D=[K.data.load(sys.argv[1]+'/exports/full',score=v) for v in ('normp','margin')]
POOL=[[K.late(s) for d in D for s in d if K.half(s['model'])==h] for h in (0,1)]; REAL=[]
for s in D[0]: y=B.without_dips(s['frame'].score.to_numpy(float)); sd=B.local_noise(y); q=np.interp(np.linspace(0,1,K.N0),np.linspace(0,1,len(sd)),sd); REAL.append((float(np.median(sd)/np.ptp(y)),q/np.median(q)))
f,_=K.SHAPES['Flat']; rng=np.random.default_rng(0); cut=[]; rand=[]; moved=curves=0
def ratios(p,c): e=[0,*c,len(p)]; v=[np.sqrt((p[a:b]**2).mean()) for a,b in zip(e,e[1:])]; return [max(a,b)/min(a,b) for a,b in zip(v,v[1:])]
for i in range(60):
    r=np.random.default_rng([i,4]); ratio,p=REAL[int(r.integers(len(REAL)))]; y=B.without_dips(f+K.draw(r,POOL[0]+POOL[1])*ratio*p); c=B.find_bends(y); curves+=bool(c)
    if not c: continue
    cut+=ratios(p,c); moved+=any(q['direction']!='flat' for q in B.describe(y,c)[0])
    for _ in range(20):
        z=[]
        while len(z)<len(c): k=int(rng.integers(3,K.N0-3)); z+=[k] if all(abs(k-j)>=3 for j in z) else []
        rand+=ratios(p,sorted(z))
print('curves with a cut',curves,'of 60; cuts',len(cut)); print('ratio of true standard deviations on the two sides: at cuts, quartiles',np.quantile(cut,[.25,.5,.75]).round(2),'; at random cuts',np.quantile(rand,[.25,.5,.75]).round(2)); print('share above 1.5: cuts',np.mean(np.array(cut)>1.5).round(3),'random',np.mean(np.array(rand)>1.5).round(3)); print('curves with a phase that is not flat',moved)
