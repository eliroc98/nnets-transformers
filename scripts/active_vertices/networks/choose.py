"""Radar axes and the averaging rule, from shifts.pkl (radar.py). Definitions: see radar.py. Added after the first look: agreement at the same threshold only, because averaging over all usable thresholds of zero
replacement (from .05) puts the others at a disadvantage. With `nozero`, zero replacement is left out everywhere (29 December, decided after the first results, because the literature
criticises it). usage: choose.py [task] [nozero]"""
import sys,pickle,itertools,json,numpy as np,pandas as pd
from pathlib import Path
from nnets_transformer.phases import graph as g
H=Path(__file__).resolve().parent; E='_task_score' if 'task' in sys.argv[1:] else ''; NZ='nozero' in sys.argv[1:]; Z=pickle.load(open(H/f'shifts{E}.pkl','rb')); E+='_nozero'*NZ; names,S=Z['names'],Z['settings']; pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
USUAL=[('Start','Fast rise'),('Fast rise','Slow rise'),('Slow rise','Plateau'),('Fast rise','Plateau')]; BLOCKS=['Topology','Hub turnover','Hub composition']; B=np.array([g.block(n) for n in names]); TASKS=['induction','ioi','gendered_pronoun','greater_than','sva']
short=lambda r:{'mean/noising/global-valid-position-mean-v1':'global mean','mean/noising/position-aligned-example-mean-v1':'position mean','zero/noising':'zero','donor/noising/resample':'resampled donor','donor/noising/matched':'matched donor, noising','donor/denoising/matched':'matched donor, denoising'}[r]
C={}
for r in Z['rows']:
  if not (NZ and short(r['rep'])=='zero'): C.setdefault((short(r['rep']),r['threshold']),{})[r['task'],r['model']]=r
n={k:next((len(d[k]['shift']) for d in C.values() if k in d and 'shift' in d[k]),0) for k in S}; at={}; i=0
for k in S: at[k]=slice(i,i+n[k]); i+=n[k]
def stack(d,what):
    a=np.full((i,len(names)),np.nan)
    for k,r in d.items():
        if what in r: a[at[k]]=r[what]
    return a
SH={c:stack(d,'shift') for c,d in C.items()}; CL={c:stack(d,'clear') for c,d in C.items()}; step=[None]*i
for d in C.values():
    for k,r in d.items():
        if 'steps' in r: step[at[k]]=r['steps']
step=np.array([' > '.join(s) if s else '' for s in step]); owner=np.empty(i,object)
for k in S: owner[at[k]]=[k]*n[k] if n[k]==0 else pd.Series([k]*n[k]).to_numpy()
def corr(a,b,least=100):
    q=np.isfinite(a)&np.isfinite(b); return np.corrcoef(a[q],b[q])[0,1] if q.sum()>=least and a[q].std()>0 and b[q].std()>0 else np.nan
R=[]
for (rep,t),d in C.items():
    u={k:np.mean([d[z]['usable'] if z in d else 0. for z in S if z[0]==k]) for k in TASKS}; R.append(dict(rep=rep,threshold=t,usable=np.mean(list(u.values())),worst=min(u.values()),edges=np.median([r['edges'] for r in d.values()])))
R=pd.DataFrame(R).set_index(['rep','threshold']).sort_index(); R['ok']=(R.worst==1)&(R.index.get_level_values('threshold')<1); ok=R.index[R.ok]
for b in BLOCKS:
    m=B==b
    for c in R.index:
        near=[corr(SH[c][:,m],SH[c[0],q][:,m]) for q in (round(c[1]-.05,2),round(c[1]+.05,2)) if (c[0],q) in SH]; R.loc[c,'near '+b]=np.nanmean(near) if np.isfinite(near).any() else np.nan
        o=pd.Series({k:corr(SH[c][:,m],SH[k][:,m]) for k in ok if k[0]!=c[0]}); R.loc[c,'others '+b]=o.groupby(level=0).mean().mean()
    for c in ok: o=[corr(SH[c][:,m],SH[k][:,m]) for k in ok if k[0]!=c[0] and k[1]==c[1]]; R.loc[c,'same threshold '+b]=np.mean(o) if o else np.nan
# shown, not used: size of the shifts; agreement of the same change between tasks of one model, and between sizes on one task
def between(a,same):
    A={(k,s):a[at[k]][list(step[at[k]]).index(s)] for k in S for s in {' > '.join(u) for u in USUAL} if s in list(step[at[k]])}; v=[corr(A[x],A[y],10) for x,y in itertools.combinations(A,2) if x[1]==y[1] and x[0][same]==y[0][same] and x[0]!=y[0]]; return np.nanmean(v) if len(v) else np.nan
for c in ok: R.loc[c,'shift size']=np.nanmean(abs(SH[c])); R.loc[c,'tasks agree']=between(SH[c],1); R.loc[c,'sizes agree']=between(SH[c],0)
R.to_csv(H/f'radar{E}.csv'); print('usable:',R.ok.sum(),'of',len(R)); print(R.groupby(level=0).agg(usable=('ok','sum')).T.to_string()); print(R[R.ok].round(2).to_string()); print('not usable, best share in the worst task\n',R[~R.ok].worst.groupby(level=0).max())
# averaging rule
out=[]
for u in USUAL:
    q=step==' > '.join(u)
    for c in ok:
        a=CL[c][q]; cnt=np.isfinite(a[:,0]).sum(); up,down=(a>0).sum(0)/max(cnt,1),(a<0).sum(0)/max(cnt,1); med=np.nanmedian(SH[c][q],0)
        for j,nm in enumerate(names): out.append(dict(step=' > '.join(u),rep=c[0],threshold=c[1],metric=nm,block=B[j],up=up[j],down=down[j],median=med[j],n=cnt))
X=pd.DataFrame(out); X['common']=np.where(X.up>=.5,1,np.where(X.down>=.5,-1,0)); X.to_csv(H/f'common{E}.csv',index=False)
g_=X.groupby(['step','block','metric']).common.agg(up=lambda v:(v>0).sum(),down=lambda v:(v<0).sum()); g_['reversal']=(g_.up>0)&(g_.down>0); print('\ncommon in at least one configuration',((g_.up>0)|(g_.down>0)).sum(),'reversed',g_.reversal.sum()); print(g_[g_.reversal].to_string())
w=X[X.common!=0].groupby(['step','metric']); print('\nwithin one replacement:'); z=X.groupby(['rep','step','metric']).common.agg(lambda v:(v>0).any() and (v<0).any()); print(z.groupby(level=0).sum().to_string())

# radar: every axis from the worst usable configuration (0) to the best (1); overall = mean over the axes
for kind in ('others','same threshold'):
    ax=[*(f'near {b}' for b in BLOCKS),*(f'{kind} {b}' for b in BLOCKS)]; V=R.loc[ok,ax].dropna(); V=V[[a for a in ax if np.ptp(V[a])>0]]; N=(V-V.min())/(V.max()-V.min()); print(f'\n## overall, agreement with {kind}'); print(N.assign(overall=N.mean(axis=1)).sort_values('overall',ascending=False).round(2).to_string())
print('\nagreement at .95 between replacements'); q=[k for k in ok if k[1]==.95]
for b in [*BLOCKS,'all']: m=(B==b)|(b=='all'); print(b); print(pd.DataFrame([[corr(SH[x][:,m],SH[y][:,m]) for y in q] for x in q],index=[k[0] for k in q],columns=[k[0] for k in q]).round(2).to_string())
