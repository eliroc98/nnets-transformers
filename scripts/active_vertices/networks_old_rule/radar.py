"""Which network configuration (replacement x threshold) to show, and whether configurations can be averaged.
Fixed before looking at any result:
- usable network: at least half of the components have a connection, and under 90% of the possible edges are present
- usable configuration: at least 90% of the networks are usable in every one of the five tasks (a missing task counts as 0)
- choosing axes, quality only: usable networks; for topology, hub turnover and hub composition each, agreement with the thresholds
  .05 away and agreement with the usable configurations of the other replacements. Agreement = correlation, over settings, phase
  changes and metrics, of how far each metric shifts (Cliff's delta)
- shown but not used to choose: difference between phases, agreement between tasks, agreement between sizes
- averaging is allowed only if no common change (clear, same direction, in at least half of the settings with that step) of a
  usable configuration is a common change in the opposite direction in another
usage: radar.py MAIN WORKERS [task]: with `task`, phases and labels come from the task score"""
import sys,os,json,glob,pickle,warnings,numpy as np,pandas as pd,multiprocessing as mp
from pathlib import Path
from nnets_transformer.phases import data,graph as g,changes as c
warnings.filterwarnings('ignore'); H=Path(__file__).resolve().parent; M=sys.argv[1]; T=[round(.05*i,2) for i in range(21)]
USUAL=[('Start','Fast rise'),('Fast rise','Slow rise'),('Slow rise','Plateau'),('Fast rise','Plateau')]; BLOCKS=['Topology','Hub turnover','Hub composition']
def files():
    out={}
    for folder in (f'{M}/artifacts/active-vertices-20261230/inputs/active_positive',):
        for f in glob.glob(f'{folder}/*.pkl'):
            if True: d=pickle.load(open(f,'rb')); out.setdefault(d['rep'],{})[d['task'],d['model'].split('/')[-1]]=f
    return out
def one(a):
    """rows per setting and threshold: share of usable networks; shift, clear direction and edges at every phase change"""
    rep,key,f,frame,phases,kinds,names,chance=a; D=pickle.load(open(f,'rb'))['D']; nodes=frame.num_nodes.iloc[0]; out=[]
    for t in T:
        d=D.get(t) or D.get(min(D,key=lambda k:abs(k-t))); x=d['X'].reindex(frame.step); e=x['num_edges'].fillna(0); ok=((x['active_nodes'].fillna(0)>=nodes/2)&(x['admissible_density'].fillna(0)<.9)).to_numpy()
        r=dict(rep=rep,threshold=t,task=key[0],model=key[1],usable=ok.mean(),edges=float((e/x['active_nodes'].where(x['active_nodes']>0)).fillna(0).median()))
        if ok.mean()>=.9:
            x=pd.DataFrame({n:x[n].bfill().ffill().fillna(0.) if n in x else 0. for n in names},index=x.index); h=chance[t] if t in chance else None
            if h is None: r['usable']=0.; out.append(r); continue
            v=g.size_free(x,nodes,h.reindex(x.index).bfill().ffill(),'active').to_numpy(float); L=len(v)-1; p=[v[g.own(a_,b_,L)] for a_,b_ in phases]
            r['shift']=np.array([g.overlap(u,w) for u,w in zip(p,p[1:])]); r['clear']=np.array([q['level'] for q in c.changes(v,phases)]); r['steps']=list(zip(kinds,kinds[1:]))
        out.append(r)
    return out
def corr(a,b,least=200):
    q=np.isfinite(a)&np.isfinite(b); return np.corrcoef(a[q],b[q])[0,1] if q.sum()>=least and a[q].std()>0 and b[q].std()>0 else np.nan
if __name__=='__main__':
    TASK=sys.argv[3:]==['task']; S=data.load(M+'/exports/full',score='margin' if TASK else data.SCORE); ph={(c_['task'],c_['model']):([tuple(q) for q in c_['stretches']],) for c_ in json.load(open(H/'cuts_task_score.json' if TASK else H.parent/'cuts.json'))}; F=files(); cols=[n for n in dict.fromkeys(k for d in F.values() for f in d.values() for z in pickle.load(open(f,'rb'))['D'].values() for k in z['X'].columns) if n not in g.LEFT_OUT]
    print(len(cols),'metrics'); J=[]
    for rep,d in F.items():
        h=pd.read_parquet(H.parent/'networks'/(rep.replace('/','_')+'.parquet')); h['threshold']=h.threshold.round(2); h={k:{t:z.set_index(['step','metric']).chance.unstack() for t,z in q.groupby('threshold')} for k,q in h.groupby(['task','model'])}
        for s in S:
            k=s['task'],s['model']
            if k in d: J.append((rep,k,d[k],s['frame'],ph[k][0],g.kinds(s['frame'].score.to_numpy(),ph[k][0]),cols,h.get(k,{})))
    with mp.get_context('fork').Pool(int(sys.argv[2])) as p: R=[r for q in p.imap_unordered(one,J,2) for r in q]
    pickle.dump(dict(rows=R,names=cols,settings=[(s['task'],s['model']) for s in S]),open(H/('shifts_task_score.pkl' if TASK else 'shifts.pkl'),'wb')); print(len(R),'rows')
