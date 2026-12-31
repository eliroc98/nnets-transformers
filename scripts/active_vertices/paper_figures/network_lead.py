"""Lead of the network over performance (fig:network-lead), method in docs/handoff-active-vertices.md. (a) median cumulative progress of network and P(correct), main configuration;
(b) median lead at every level, three configurations. Settings with a fast rise. usage: network_lead.py ARTIFACTS OUT_FOLDER"""
import sys,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from pathlib import Path
from nnets_transformer.phases.lead import progress,KEYS
O,D=Path(sys.argv[1]),Path(sys.argv[2]); C=[('global-mean_0.50','Global mean, 0.50','#d1661f','s'),('position-mean_0.95','Position-specific mean, 0.95','#2f8f5b','^'),('resampled-donor_0.90','Resampled donor, 0.90','#9a4fb0','D')]
L=np.round(np.arange(.05,.96,.05),2); at=lambda s:np.maximum(np.asarray(s,float),.5); grow=lambda v:np.maximum.accumulate(pd.Series(np.asarray(v,float)).rolling(3,center=True,min_periods=2).median().to_numpy())
def read(n):
    f=O/'configurations'/n; P=progress(pd.read_parquet(f/'graph_series.parquet')); ph=pd.read_parquet(f/'graph_phases.parquet').drop_duplicates([*KEYS,'phase']); rise=ph[ph.kind=='Fast rise'].drop_duplicates(KEYS).set_index(KEYS)['first']; out={}
    for k,q in P.groupby(KEYS):
        if k in rise.index: q=q.sort_values('step'); g,w=grow(q.graph),grow(q.way); out[k]=dict(step=q.step.to_numpy(),g=g,w=w,rise=(g[int(rise[k])],w[int(rise[k])]))
    return out
def first(step,v,l): i=np.flatnonzero(v>=l-1e-9); return at(step[i[0]]) if len(i) else np.nan
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'text.color':'#14110f'}); F,(a,b)=plt.subplots(1,2,figsize=(7.2,2.75)); rows=[]
for i,(n,l,col,mk) in enumerate(C):
    S=read(n); R=np.array([[np.log2(first(s['step'],s['w'],v)/first(s['step'],s['g'],v)) for v in L] for s in S.values()]); mod=np.array([k[1] for k in S]); u=np.unique(mod); rng=np.random.default_rng(0); assert np.isfinite(R).all(),(n,'level not reached',np.isnan(R).sum())
    B=np.array([np.median(np.concatenate([R[mod==x] for x in rng.choice(u,len(u))]),0) for _ in range(2000)]); lo,hi=np.quantile(B,[.025,.975],0); m=np.median(R,0); mean=R.mean(1); Q=np.array([s['rise'] for s in S.values()])
    rows.append(pd.DataFrame(dict(configuration=n,level=L,median=m,low=lo,high=hi,q25=np.quantile(R,.25,0),q75=np.quantile(R,.75,0),network_first=(R>0).sum(0),same=(R==0).sum(0),settings=len(R))))
    print(f'\n#### {n}: {len(S)} settings with a fast rise; levels defined on the running maximum'); print(rows[-1][rows[-1].level.isin([.05,.1,.3,.5,.7,.9,.95])].drop(columns='configuration').round(2).to_string(index=False)); print('mean lead over all levels: positive in',(mean>0).sum(),'zero',(mean==0).sum(),'negative',(mean<0).sum(),'| median',round(np.median(mean),2),'| progress at the onset of the fast rise, network and score, median',np.median(Q,0).round(2).tolist(),'quarters of the network',np.quantile(Q[:,0],[.25,.75]).round(2).tolist())
    b.fill_between(L*100,lo,hi,color=col,alpha=.15,lw=0); b.plot(L*100,m,color=col,lw=1.6,marker=mk,ms=3.2,label=l)
    if i==0:
        st=sorted(set.intersection(*(set(s['step']) for s in S.values()))); print('shared checkpoints',len(st))
        for k,name,c in (('g','network','#3f2391'),('w','performance','#c4600c')): z=np.array([pd.Series(s[k],s['step']).loc[st].to_numpy() for s in S.values()]); q=np.quantile(z,[.25,.5,.75],0); a.fill_between(at(st),q[0],q[2],color=c,alpha=.16,lw=0); a.plot(at(st),q[1],color=c,lw=1.7,label=name); print(name,{int(t):round(float(v),2) for t,v in zip(st,q[1]) if t in (0,8,64,256,512,1000,2000,3000,5000,10000,20000,50000,100000)})
a.set_xscale('log'); a.set_xticks([.5,8,64,512,4000,30000,1.43e5],['0','8','64','512','4k','30k','143k']); a.minorticks_off(); a.set_xlim(.5,1.43e5); a.set_ylim(-.02,1.12); a.set_yticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%']); a.set_xlabel('training step'); a.set_ylabel('cumulative progress'); a.legend(frameon=False,loc='upper left',fontsize=7.5,handlelength=1.3)
b.axhline(0,color='#6b6459',lw=.8,ls='--'); b.set_xticks([10,30,50,70,90],['10%','30%','50%','70%','90%']); b.set_xlabel('level of progress'); b.set_ylabel('median lead of the network\n(doublings of the training step)'); b.legend(frameon=False,fontsize=7,loc='upper right',handlelength=1.6)
for x,t in ((a,'(a) Progress over training'),(b,'(b) Lead at every level')): x.set_title(t,loc='left',fontsize=8.5,weight='bold'); x.grid(axis='y',color='#e8e8ee',lw=.6); x.set_axisbelow(True)
F.tight_layout(w_pad=2); F.savefig(D/'network_lead.pdf'); F.savefig(D/'network_lead.png',dpi=170); pd.concat(rows).to_csv(O/'configurations/network_lead.csv',index=False)
