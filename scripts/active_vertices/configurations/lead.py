"""Halfway steps of graph and score in every configuration, and whether tasks of one model that learn earlier also have the earlier graph. usage: lead.py ARTIFACTS"""
import sys,numpy as np,pandas as pd
from itertools import permutations
from pathlib import Path
from nnets_transformer.phases.lead import progress,halves
O=Path(sys.argv[1])
for n in ('global-mean_0.50','position-mean_0.95','resampled-donor_0.90'):
    f=O/'configurations'/n; h=halves(progress(pd.read_parquet(f/'graph_series.parquet')),pd.read_parquet(f/'graph_phases.parquet').drop_duplicates(['task','model','phase'])); d=h.dropna()
    lead=np.log2(d.score/d.graph.clip(lower=1)); rs=[(q.graph.rank().corr(q.score.rank()),len(q)) for _,q in d.groupby('model') if len(q)>=3 and q.graph.nunique()>1 and q.score.nunique()>1]
    print(n,'settings',len(h),'usable',len(d),'graph first',(d.graph<d.score).sum(),'same',(d.graph==d.score).sum(),'median steps',d.graph.median(),d.score.median(),'at rise',h[['graph_at_rise','score_at_rise']].median().round(2).tolist(),'| within a model, order of tasks: mean r',round(np.mean([r for r,_ in rs]),2),'positive in',sum(r>0 for r,_ in rs),'of',len(rs)); print('   by task graph/score',{t:(q.graph.median(),q.score.median()) for t,q in d.groupby('task')})
