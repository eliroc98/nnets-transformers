"""Which way of splitting a score curve into phases is best? One comparison in which only two things change: what a phase is
(level / free line / connected line) and its noise (one for the curve / own per phase). Everything else is shared: the
handling of isolated outliers, autocorrelation, shortest phase, and how the price of a cut is set.
Fixed before looking at any result:
- price of a cut: 5% of curves with no change get a cut; noise like that in the late part (from step 50,000) of real curves
  of half of the model sizes; methods are then judged on the other half, and the halves are swapped
- winner: lowest mean surprise (minus log density) of hidden checkpoints, over blocks of 3 and 12; methods whose mean paired
  difference from the best is under one standard error (over model sizes) are tied, and the most stable cuts win
usage: choose.py MAIN PART WORKERS; PART = calibrate, heldout, simulated. Needs src on PYTHONPATH."""
import json,sys,os,numpy as np,pandas as pd,multiprocessing as mp,ruptures as rpt
from scipy.stats import t as student
from nnets_transformer.phases import data,rule as B
from folders import fits
H=fits(sys.argv[1]); N0=154; NU=B.NEAR
SIZES='14m 31m 70m 160m 410m 1b 1.4b 2.8b 6.9b 12b'.split(); half=lambda model:SIZES.index(model.replace('pythia-',''))%2
# ---- the six methods
def sums(y):
    n=len(y); x=np.arange(n,dtype=float); z=y-y.mean(); c=lambda v:np.r_[0,np.cumsum(v)]; d=lambda v:c(v)[None]-c(v)[:,None]
    return d(np.ones(n)),d(x),d(z),d(x*x),d(x*z),d(z*z)
def separate(y,shape,own,price,shortest=3):
    """exact best split (optimal partitioning) when phases do not have to connect"""
    n=len(y); noise=B.local_noise(y); noise=np.full(n,1e-9) if noise is None else noise; us=np.median(noise); W,X,Y,XX,XY,YY=sums(y)
    with np.errstate(all='ignore'):
        e=YY-Y*Y/W
        if shape=='line': e=e-(XY-X*Y/W)**2/(XX-X*X/W)
        e=np.maximum(e,0); c=np.r_[0,np.cumsum(noise**2)]; around=(c[None]-c[:,None])/W
        C=2*W*np.log(np.sqrt((e+NU*around)/(W+NU))/us) if own else e/us**2
    C=C/B.inflation(y); C[~(W>=shortest)]=np.inf; F=np.full(n+1,np.inf); F[0]=-price; last=np.zeros(n+1,int)
    for t in range(shortest,n+1): v=F[:t]+C[:t,t]+price; last[t]=v.argmin(); F[t]=v[last[t]]
    out,t=[],n
    while last[t]>0: t=last[t]; out.append(int(t))
    return out[::-1]
class Shared(B.Split):
    """connected lines, one noise for the whole curve"""
    def error(self,bends):
        bends=tuple(bends)
        if bends not in self.known:
            k=[0,*bends,self.n-1]; q=[self.stretch(a,b)[1] for a,b in zip([0,*bends],[*bends,self.n])]; m=len(k); M=np.zeros((m,m)); g=np.zeros(m); yy=0
            for i,p in enumerate(q): M[i,i]+=p[0]; M[i,i+1]+=p[1]; M[i+1,i]+=p[1]; M[i+1,i+1]+=p[2]; g[i]+=p[3]; g[i+1]+=p[4]; yy+=p[5]
            v=np.clip(np.linalg.solve(M+1e-9*np.trace(M)/m*np.eye(m),g),0,self.high-self.low); self.known[bends]=max(v@M@v-2*v@g+yy,0)/self.usual**2/self.inflation
        return self.known[bends]
def connected(y,own,price):
    k=price/np.log(len(y))
    if own: return B.find_bends(y,price=k,dips=True)
    S=Shared(y,k); keep=B.weights; B.weights=lambda s:np.ones(len(s)); starts=[b for b,_ in B.Lines(y,most=8).path()]; B.weights=keep
    if S.allowed(starts[-1]): starts+=[starts[-1][:i]+starts[-1][i+1:] for i in range(len(starts[-1]))]
    return min((S.improve(b) for b in starts),key=S.total)
def rbf(y,price): z=(y-y.mean())/max(y.std(),1e-12); return [int(b) for b in rpt.Pelt(model='rbf',min_size=3,jump=1).fit(z[:,None]).predict(pen=price)[:-1]]
# name: (finder(y, price), what a phase is, own noise); prices are in units of log(number of checkpoints)
M={'1 Level, one noise':(lambda y,p:separate(y,'level',False,p),'level',False),'2 Level, own noise':(lambda y,p:separate(y,'level',True,p),'level',True),
   '3 Free lines, one noise':(lambda y,p:separate(y,'line',False,p),'line',False),'4 Free lines, own noise':(lambda y,p:separate(y,'line',True,p),'line',True),
   '5 Connected, one noise':(lambda y,p:connected(y,False,p),'connected',False),'6 Connected, own noise':(lambda y,p:connected(y,True,p),'connected',True),
   '7 RBF PELT':(rbf,'line',True)}
ASIS={'6 as it is now':('6 Connected, own noise',B.PRICE),'7 as in the first dashboard':('7 RBF PELT',1.)}
SPEC={k:v for k,v in M.items()}|{k:M[v] for k,(v,_) in ASIS.items()}
def price(name,h): return ASIS[name][1] if name in ASIS else PRICES[name][h]
def find(name,y,h): return SPEC[name][0](y,price(name,h)*np.log(len(y))) if np.ptp(y)>1e-12 else []
# ---- noise of real curves
def late(s):
    """standardised noise of the late part: what a straight line through the 15 checkpoints on each side does not explain"""
    f=s['frame']; y=B.without_dips(f.score.to_numpy(float))[f.step.to_numpy()>=50000]; n=len(y); r=np.zeros(n)
    for i in range(n): a,b=max(0,i-15),min(n,i+16); x=np.arange(a,b); r[i]=y[i]-np.polyval(np.polyfit(x,y[a:b],1),i)
    return (r-r.mean())/max(r.std(),1e-12)
def draw(r,pool,n=N0):
    """noise in which nothing changes, by construction: lag-one correlation and random shocks (with outliers) of one real curve"""
    e=pool[int(r.integers(len(pool)))]; c=float(np.clip(e[1:]@e[:-1]/(e@e),0,.9)); u=e[1:]-c*e[:-1]; u=(u-u.mean())/u.std(); o=np.zeros(n+30)
    for t in range(1,n+30): o[t]=c*o[t-1]+(1-c*c)**.5*u[int(r.integers(len(u)))]
    return o[30:]
def critical(a):
    """the price at which a flat curve gets its last cut (lower than the first one tried is not needed for the 5% limit)"""
    name,h,i=a; y=B.without_dips(.5+.01*draw(np.random.default_rng([i,h]),POOL[h])); lo,hi=np.log(.4 if name[0]=='7' else 1.5),np.log(40)
    if not SPEC[name][0](y,np.exp(lo)*np.log(N0)): return name,h,np.exp(lo)
    for _ in range(7):
        m=(lo+hi)/2
        if SPEC[name][0](y,np.exp(m)*np.log(N0)): lo=m
        else: hi=m
    return name,h,np.exp(hi)
# ---- prediction of hidden checkpoints
def predict(y,tr,cuts,shape,own,sd):
    n=len(y); x=np.arange(n)
    if shape=='connected':
        w=1/sd if own else np.ones(n); k=[0,*cuts,n-1]; D=np.column_stack([np.interp(x,k,r) for r in np.eye(len(k))])
        return D@np.clip(np.linalg.lstsq(D[tr]*w[tr,None],y[tr]*w[tr],rcond=None)[0],y[tr].min(),y[tr].max())
    o=np.zeros(n)
    for a,b in zip([0,*cuts],[*cuts,n]):
        s=(x>=a)&(x<b); q=tr&s; o[s]=np.interp(x[s],x[tr],y[tr]) if not q.any() else np.polyval(np.polyfit(x[q],y[q],1 if shape=='line' and q.sum()>2 else 0),x[s])
    return o
def surprise(y,f,tr,cuts,us,own):
    n=len(y); x=np.arange(n); o=np.zeros(n); c=cuts if own else []
    for a,b in zip([0,*c],[*c,n]):
        s=(x>=a)&(x<b); q=s&tr; m=q.sum(); v=((((y-f)[q]**2).sum()+NU*us**2)/(m+NU))**.5; o[s]=np.log(v/us)-student.logpdf((y-f)[s]/v,m+NU)
    return o
def heldout(a):
    score,s=a; y=B.without_dips(s['frame'].score.to_numpy(float)); n=len(y); sd=B.local_noise(y); us=np.median(sd); h=1-half(s['model']); rng=np.random.default_rng(0); st=s['frame'].step.to_numpy()
    keep=[np.sort(rng.choice(n,int(.9*n),replace=False)) for _ in range(20)]; folds=[]
    for b in (3,12):
        for _ in range(2): g=np.repeat(rng.permutation(-(-n//b))%5,b)[:n]; folds+=[(b,g!=f) for f in range(5)]
    A={}; acc={}
    for v in SPEC:
        c=find(v,y,h); r=[[int(k[i]) for i in find(v,y[k],h)] for k in keep]; A[v]=dict(cuts=len(c),stable=np.mean(np.array(B.support(c,r,near=3))>=.8) if c else np.nan,at=' '.join(str(int(st[i])) for i in c)); acc[v]={3:[],12:[]}
    for v in ('8 Random cuts','No cuts, one line'): A[v]=dict(cuts=A['6 as it is now']['cuts']*v.startswith('8'),stable=np.nan,at=''); acc[v]={3:[],12:[]}
    for b,tr in folds:
        tr=tr.copy(); tr[[0,n-1]]=True; te=~tr; k=np.flatnonzero(tr); c={v:sorted({int(k[i]) for i in find(v,y[k],h)}) for v in SPEC}; r=[]
        while len(r)<len(c['6 as it is now']): q=int(rng.integers(3,n-3)); r+=[q] if all(abs(q-i)>=3 for i in r) else []
        c['8 Random cuts'],c['No cuts, one line']=sorted(r),[]
        for v,cc in c.items(): _,shape,own=SPEC.get(v,(0,'connected',True)); f=predict(y,tr,cc,shape,own,sd); u=surprise(y,f,tr,cc,us,own)[te]; acc[v][b].append((np.minimum(abs(y-f)[te]/sd[te],10).mean(),np.minimum(u,10).mean(),np.median(u)))
    return [dict(score=score,task=s['task'],model=s['model'],method=v,**A[v],**{f'{m} {b}':np.mean([z[i] for z in acc[v][b]]) for b in (3,12) for i,m in enumerate(('error','surprise','median'))}) for v in A]
# ---- curves with known cuts
X=np.arange(N0,dtype=float); g=lambda c,w:1/(1+np.exp(-(X-c)/w)); S1=(g(13.2,.6)-g(13.2,.6)[11])/(1-g(13.2,.6)[11])*(X>11); P=lambda a,b:(np.interp(X,a,b),a[1:-1])
SHAPES={'Flat':P([0,153],[0,0]),'Steady rise':P([0,153],[0,1]),'Learned, flat':P([0,11,15,153],[0,0,1,1]),'Learned, slow rise, flat':P([0,11,15,60,153],[0,0,.8,1,1]),'Learned, falls':P([0,11,15,60,153],[0,0,1,1,.8]),'Jump':(1.*(X>=12),[12]),
  'Smooth: learned, flat':(S1,[11,16]),'Smooth: learned, slows down':(.8*S1+.2*np.where(X>15,1-np.exp(-(X-15)/20),0),[11,16]),'Smooth: learned, slow wave down':(S1-.15*g(75,8)*(X>16),[11,16,75])}
def simulated(a):
    k,noise,i=a; r=np.random.default_rng([i,len(k)]); f,t=SHAPES[k]; ratio,profile=REAL[int(r.integers(len(REAL)))]; e=draw(r,POOL[0]+POOL[1])*ratio
    if noise=='as in real curves': e=e*profile
    y=B.without_dips(f+e); o=[]; tol=lambda q:20 if q>=40 else 4
    for v in SPEC:
        c=SPEC[v][0](y,(ASIS[v][1] if v in ASIS else np.mean(PRICES[v]))*np.log(N0)); h=predict(y,np.ones(N0,bool),c,SPEC[v][1],SPEC[v][2],B.local_noise(y))
        o.append(dict(curve=k,noise=noise,method=v,cuts=len(c),found=np.mean([any(abs(z-q)<=tol(q) for z in c) for q in t]) if t else np.nan,extra=any(all(abs(z-q)>tol(q) for q in t) for z in c),off=np.sqrt(((h-f)**2).mean())/ratio))
    return o
if __name__=='__main__':
    X_=sys.argv[1]+'/exports/full'; PART=sys.argv[2]; pd.set_option('display.width',240); pd.set_option('display.max_columns',40)
    D={k:data.load(X_,score=v) for k,v in (('P(correct)','normp'),('Task score','margin'))}
    POOL=[[late(s) for d in D.values() for s in d if half(s['model'])==h] for h in (0,1)]; csv=lambda r,f:pd.DataFrame(r).to_csv(f'{H}/{f}.csv',index=False)
    if PART!='calibrate': PRICES=json.load(open(H+'/prices.json'))
    REAL=[]
    for s in D['P(correct)']: y=B.without_dips(s['frame'].score.to_numpy(float)); sd=B.local_noise(y); q=np.interp(np.linspace(0,1,N0),np.linspace(0,1,len(sd)),sd); REAL.append((float(np.median(sd)/np.ptp(y)),q/np.median(q)))
    with mp.get_context('fork').Pool(int(sys.argv[3])) as p:
        if PART=='calibrate':
            Q=pd.DataFrame(p.map(critical,[(v,h,i) for i in range(int(sys.argv[4]) if len(sys.argv)>4 else 200) for h in (0,1) for v in M],4),columns='method half price'.split()); csv(Q,'critical'); q=Q.groupby(['method','half']).price.quantile(.95).unstack(); json.dump({v:q.loc[v].tolist() for v in q.index},open(H+'/prices.json','w')); print(q.round(2).to_string())
            for v,(m,k) in ASIS.items(): print(v,'price',k,'false cuts in',(Q[Q.method==m].price>k).mean().round(3))
        elif PART=='heldout':
            J=[(k,s) for k,d in D.items() for s in d if k=='P(correct)' or s['task'] not in ('greater_than','sva')]  # those two: same curve in both scores, rescaled
            J=J[:int(sys.argv[4])] if len(sys.argv)>4 else J; R=pd.DataFrame([x for r in p.map(heldout,J,1) for x in r]); csv(R,'heldout')
            for k,d in R.groupby('score'): print(k); print(d.groupby('method').mean(numeric_only=True).round(3).to_string())
        else:
            n=int(sys.argv[4]) if len(sys.argv)>4 else 40; R=pd.DataFrame([x for r in p.map(simulated,[(k,z,i) for k in SHAPES for z in ('even','as in real curves') for i in range(n)],2) for x in r]); csv(R,'simulated')
            print(R.groupby(['noise','method'])[['cuts','found','extra','off']].mean().round(3).to_string()); print(R.groupby(['curve','method'])[['found','extra']].mean().unstack(0).round(2).to_string())
