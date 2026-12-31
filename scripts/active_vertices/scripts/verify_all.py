"""Over all vertices the new code must give the saved results. inputs: metrics by checkpoint at .85, .9 and .95 against the saved files; chance: random networks of the three configurations.
usage: verify_all.py MAIN INPUTS_ALL [CHECK_ALL]"""
import sys,glob,pickle,os,numpy as np,pandas as pd; from pathlib import Path
M,I=Path(sys.argv[1]),Path(sys.argv[2]); W={}; n=0
for f in sorted(glob.glob(str(I/'*.pkl'))):
    b=os.path.basename(f); old=M/'artifacts'/('pythia-12b-clean-20261229' if 'pythia-12b' in b else 'phases-20261228')/'inputs'/b; new,old=(pickle.load(open(x,'rb')) for x in (f,old)); assert new['rep']==old['rep']; n+=1
    for t,d in new['D'].items():
        a=next(v for u,v in old['D'].items() if np.isclose(u,t))['X']; x=d['X']; assert list(a.index)==list(x.index),b
        if set(a)!=set(x): print('columns differ',b,t,set(a)^set(x))
        for c in a:
            if c not in x: continue
            g='mean/median and counts' if ':' not in c else c.split(':')[0]; u,v=a[c].to_numpy(),x[c].to_numpy(); z=np.abs(u-v); W.setdefault(g,[]).append((np.nanmax(z) if np.isfinite(z).any() else 0,(np.nan_to_num(z)>1e-9).mean(),int((np.isnan(u)!=np.isnan(v)).sum())))
print(n,'files')
for g,v in W.items(): v=np.array(v); print(f'{g:24} largest difference {v[:,0].max():.3g}; checkpoints that differ {v[:,1].mean():.4%}; gaps in one only {int(v[:,2].sum())}')
if sys.argv[3:]:
    for c in ('global-mean_0.85','position-mean_0.95','resampled-donor_0.95'):
        f=Path(sys.argv[3])/'configurations'/c/'graph_chance.parquet'
        if not f.exists(): continue
        a,b=(pd.read_parquet(x).sort_values(['task','model','step','metric']).reset_index(drop=True) for x in (M/'artifacts/phases-first-20261229/configurations'/c/'graph_chance.parquet',f)); print(c,'random networks: rows',len(a),len(b),'largest difference',{k:float(np.abs(a[k]-b[k]).max()) for k in ('own','chance','spread')})
