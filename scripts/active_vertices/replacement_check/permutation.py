"""Main measure of step 1, steps from 4000: do tasks whose prompts differ more in their tokens have more edges, and are the graph distances ordered like the differences in variation?
p: share of the 120 ways to assign the five variation values to the tasks that do at least as well (smallest possible 1/120 = .008). usage: permutation.py ARTIFACTS"""
import sys,numpy as np,pandas as pd
from itertools import combinations,permutations
from pathlib import Path
from nnets_transformer.phases.graph import block
O=Path(sys.argv[1]); W=O/'configurations'; V=pd.read_csv(O/'replacement_check/prompts.csv',index_col=0).different_token; T=list(V.index)
C={'global mean .50':W/'global-mean_0.50','global mean .95':W/'same_threshold/global_mean','position mean .95':W/'position-mean_0.95','resampled .90':W/'resampled-donor_0.90','resampled .95':W/'resampled-donor_0.95'}
r=lambda a,b:pd.Series(np.asarray(a,float)).corr(pd.Series(np.asarray(b,float)),method='spearman'); pr=list(combinations(range(5),2)); perms=[V.to_numpy()[list(p)] for p in permutations(range(5))]
for when,a,b in (('untrained, step 0',0,0),('from step 4000',4000,1e9)):
  for n,f in C.items():
    s=pd.read_parquet(f/'graph_series.parquet'); s=s[s.step.between(a,b)]; names=[c for c in s if c not in('step','score','task','model') and s[c].std()>1e-12]; m=s.groupby(['model','task'])[names].mean(); e=m.edges_per_node.unstack()[T]; z=(m-m.mean())/m.std(); D=np.mean([[np.abs(z.loc[k,t1]-z.loc[k,t2]).mean() for t1,t2 in combinations(T,2)] for k in e.index],0)
    d=[r(D,[abs(v[i]-v[j]) for i,j in pr]) for v in perms]; q=[np.mean([r(x,v) for x in e.to_numpy()]) for v in perms]
    print(f'{when:18}{n:18} distances r {d[0]:.2f} p {np.mean(np.array(d)>=d[0]-1e-9):.3f} | edges per node r (mean of sizes) {q[0]:.2f} p {np.mean(np.array(q)>=q[0]-1e-9):.3f} positive in {sum(r(x,V)>0 for x in e.to_numpy())}/10 sizes')
