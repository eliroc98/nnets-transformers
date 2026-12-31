"""Ranking of the retained configurations without training phases (requested on 30 December 2026: ranking by shifts between phases was circular).
Two configurations are compared by the Spearman correlation, across the checkpoints of a setting, of each chance-corrected measure (graph.size_free);
correlations are averaged over the measures of a category, then over settings. A correlation is undefined if a measure is constant in either
configuration; undefined ones are left out and counted. Retained: no empty network in any setting, threshold below 1.
Six quantities: nearby thresholds (.05 away, never 1; a neighbour that is not retained counts in the settings where it has no empty network) and
retained configurations of the other replacements (mean over thresholds, then over replacements), each for the three categories.
Over active vertices, turnover and composition of betweenness hubs are left out (graph.left_out).
usage: rank_series.py MAIN FOLDER active|all WORKERS [CHANCE] (FOLDER holds radar.py; CHANCE the random networks, by default FOLDER)"""
import sys,pickle,warnings,importlib.util,numpy as np,pandas as pd,multiprocessing as mp
from pathlib import Path
from scipy.stats import rankdata
from nnets_transformer.phases import data,graph as g
warnings.filterwarnings('ignore'); M,H,VERT=sys.argv[1],Path(sys.argv[2]).resolve(),sys.argv[3]; CH=Path(sys.argv[5]) if len(sys.argv)>5 else H
sp=importlib.util.spec_from_file_location('radar',H/'radar.py'); radar=importlib.util.module_from_spec(sp); sp.loader.exec_module(radar)
BLOCKS=radar.BLOCKS; T=[t for t in radar.T if t<1]
SHORT={'mean/noising/global-valid-position-mean-v1':'global mean','mean/noising/position-aligned-example-mean-v1':'position mean','donor/noising/resample':'resampled donor'}
def one(a):
    """standardised ranks (checkpoints x measures; NaN if constant) at every threshold without empty networks"""
    rep,key,f,frame,names,chance=a; D=pickle.load(open(f,'rb'))['D']; nodes=frame.num_nodes.iloc[0]; out={}
    for t in T:
        d=D.get(t) or D.get(min(D,key=lambda k:abs(k-t))); x=d['X'].reindex(frame.step)
        if not (x['num_edges'].fillna(0)>0).all(): continue
        if t not in chance: raise ValueError(f'no random networks: {rep} {key} {t}')
        x=pd.DataFrame({n:x[n].bfill().ffill().fillna(0.) if n in x else 0. for n in names},index=x.index)
        v=g.size_free(x,nodes,chance[t].reindex(x.index).bfill().ffill(),VERT).to_numpy(float); v=np.round(v,12)
        r=rankdata(v,axis=0); r-=r.mean(0); s=np.sqrt((r**2).sum(0)); out[t]=r/np.where(s>0,s,np.nan)
    return SHORT[rep],key,out
if __name__=='__main__':
    S=data.load(M+'/exports/full',score=data.SCORE); F={r:d for r,d in radar.files().items() if r in SHORT}; assert len(F)==3
    names=[n for n in dict.fromkeys(k for d in F.values() for f in d.values() for z in pickle.load(open(f,'rb'))['D'].values() for k in z['X'].columns) if not g.left_out(n,VERT)]
    B=np.array([g.block(n) for n in names]); J=[]; keys=[(s['task'],s['model']) for s in S]
    for rep,d in F.items():
        assert not set(keys)-set(d),(rep,'missing settings',set(keys)-set(d))
        h=pd.read_parquet(CH/(rep.replace('/','_')+'.parquet')); h['threshold']=h.threshold.round(2)
        h={k:{t:z.set_index(['step','metric']).chance.unstack() for t,z in q.groupby('threshold')} for k,q in h.groupby(['task','model'])}
        J+=[(rep,k,d[k],s['frame'],names,h.get(k,{})) for s in S for k in [(s['task'],s['model'])]]
    Q={}
    with mp.get_context('fork').Pool(int(sys.argv[4])) as p:
        for r,k,o in p.imap_unordered(one,J,2):
            for t,v in o.items(): Q.setdefault((r,t),{})[k]=v
    kept=sorted(c for c,d in Q.items() if len(d)==len(keys)); print(len(names),'measures',{b:int((B==b).sum()) for b in BLOCKS}); print('retained',len(kept),'of',3*21,pd.Series([c[0] for c in kept]).value_counts().to_dict()); memo={}
    def agree(a,b):
        """per category: mean correlation, undefined and all correlations"""
        a,b=sorted((a,b))
        if (a,b) not in memo:
            both=[k for k in keys if k in Q.get(a,{}) and k in Q.get(b,{})]; r=np.array([(Q[a][k]*Q[b][k]).sum(0) for k in both]).reshape(len(both),len(names))
            memo[a,b]={x:(np.nanmean(np.nanmean(r[:,B==x],1)) if len(r) else np.nan,int(np.isnan(r[:,B==x]).sum()),r[:,B==x].size,len(both)) for x in BLOCKS}
        return memo[a,b]
    R=pd.DataFrame(index=pd.MultiIndex.from_tuples(kept,names=['rep','threshold'])); U=[]
    for c in kept:
        near=[agree(c,(c[0],q)) for q in (round(c[1]-.05,2),round(c[1]+.05,2)) if 0<=q<1 and (c[0],q) in Q]; oth={k:agree(c,k) for k in kept if k[0]!=c[0]}
        for x in BLOCKS:
            R.loc[c,'near '+x]=np.nanmean([n[x][0] for n in near]); R.loc[c,'others '+x]=pd.Series({k:v[x][0] for k,v in oth.items()}).groupby(level=0).mean().mean()
    for (a,b),v in memo.items(): U+=[dict(a=f'{a[0]} {a[1]}',b=f'{b[0]} {b[1]}',category=x,agreement=v[x][0],undefined=v[x][1],correlations=v[x][2],settings=v[x][3]) for x in BLOCKS]
    U=pd.DataFrame(U); U.to_csv(H/'rank_series_pairs.csv',index=False); R=R[[f'{w} {x}' for w in ('near','others') for x in BLOCKS]]
    V=(R-R.min())/(R.max()-R.min()); V['overall']=V.mean(axis=1); pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
    R.join(V.add_prefix('scaled ')).to_csv(H/'rank_series.csv')
    print('\n## correlations\n'+R.round(3).to_string()); print('\n## rescaled\n'+V.sort_values('overall',ascending=False).round(3).to_string())
    z=U.groupby('category')[['undefined','correlations']].sum().loc[BLOCKS]; z.loc['all']=z.sum(); z['share']=(z.undefined/z.correlations).round(4); print('\n## undefined correlations, over the pairs compared\n'+z.to_string())
