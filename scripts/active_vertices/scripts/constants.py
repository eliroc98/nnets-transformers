"""Measures that never or hardly change, per configuration over active vertices. usage: constants.py ROOT NAME..."""
import sys,pandas as pd,numpy as np; from pathlib import Path; from nnets_transformer.phases.graph import block
for n in sys.argv[2:]:
    s=pd.read_parquet(Path(sys.argv[1])/'configurations'/n/'graph_series.parquet'); names=[c for c in s if c not in ('step','score','task','model')]; dead=[c for c in names if s[c].std()<=1e-12]; r=[]
    for k,q in s.groupby(['task','model']):
        for c in names: v=q[c].round(12); r.append((c,block(c),v.nunique()==1,v.value_counts().iloc[0]/len(v)>=.9,v.isna().any()))
    r=pd.DataFrame(r,columns='metric block constant nearly gap'.split()); print('\n####',n,len(names),'measures; the same value in every network:',dead or 'none'); print('trajectories (measure x setting):',r.groupby('block')[['constant','nearly','gap']].mean().round(3).to_dict('index'))
    z=r.groupby('metric').constant.sum(); print('constant within a setting in at least half of the 50 settings:',z[z>=25].sort_values(ascending=False).to_dict())
