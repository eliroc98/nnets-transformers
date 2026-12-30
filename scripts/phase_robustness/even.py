"""Are slope and noise the same in both halves of each phase? For every method, long phases from step 512 on. usage: even.py MAIN WORKERS"""
import sys,os,numpy as np,pandas as pd,multiprocessing as mp
from nnets_transformer.phases import data,rule as B
from folders import fits
H=fits(sys.argv[1])
q=lambda v:np.maximum(1.4826*np.median(np.abs(v-np.median(v,-1,keepdims=True)),-1),1e-12)
def halves(Z):
    """(bend, noise ratio) of each row"""
    n=Z.shape[1]; x=np.arange(n)-(n-1)/2; e=Z-np.outer(np.ones(len(Z)),x*0)-np.array([np.polyval(np.polyfit(x,z,1),x) for z in Z]); c=np.array([np.polyfit(x,r,2)[0] for r in e])*(n/2)**2; d=np.diff(Z); h=n//2
    return abs(c)/np.maximum(e.std(1),1e-12),abs(np.log(q(d[:,:h])/q(d[:,h:])))
def one(a):
    y,st,at,key=a; rng=np.random.default_rng(0); R=[]; c=[int(np.searchsorted(st,int(v))) for v in at.split()]; n=len(y)
    for a,b in zip([0,*c],[*c,n]):
        if b-a<13 or st[a]<512: continue
        z=y[a:b]; m=len(z); l=np.polyval(np.polyfit(np.arange(m),z,1),np.arange(m)); e=z-l; r=np.clip(np.corrcoef(e[1:],e[:-1])[0,1],0,.9); u=rng.normal(size=(300,m+20))
        for j in range(1,m+20): u[:,j]=r*u[:,j-1]+(1-r*r)**.5*u[:,j]
        o=halves(z[None]); N=halves(l+u[:,20:]*e.std()); R.append(dict(key,checkpoints=m,slope=(1+(N[0]>=o[0][0]).sum())/301,noise=(1+(N[1]>=o[1][0]).sum())/301))
    return R
if __name__=='__main__':
    X=pd.read_csv(H+'/heldout.csv').fillna({'at':''}); X=X[(X.score=='P(correct)')&X.method.str[0].isin(list('1234567'))]; D={(s['task'],s['model']):s['frame'] for s in data.load(sys.argv[1]+'/exports/full')}
    J=[(B.without_dips(D[r.task,r.model].score.to_numpy(float)),D[r.task,r.model].step.to_numpy(),str(r.at),dict(task=r.task,model=r.model,method=r.method)) for r in X.itertuples()]
    with mp.get_context('fork').Pool(int(sys.argv[2])) as p: E=pd.DataFrame([x for r in p.map(one,J,4) for x in r])
    E.to_csv(H+'/even.csv',index=False); print(E.assign(slope=E.slope<.05,noise=E.noise<.05,either=(E.slope<.05)|(E.noise<.05)).groupby('method')[['slope','noise','either']].agg('mean').round(3).assign(phases=E.groupby('method').size()).to_string())
