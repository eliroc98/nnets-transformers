"""Do hub sets recomputed over all vertices differ from the exported ones only where values tie at the elbow? usage: verify_ties.py MAIN"""
import sys,numpy as np,pandas as pd
from nnets_transformer.analysis.longitudinal import hub_set
from nnets_transformer.dashboard import rq; from nnets_transformer.dashboard.repository import Repository
R=Repository([sys.argv[1]+'/exports/full']); fr=rq.latest_full_exports(R); same=tie=other=0
for model,task in (('pythia-70m','ioi'),('pythia-14m','sva'),('pythia-160m','induction'),('pythia-410m','greater_than')):
    r=fr[(fr.model.str.endswith(model))&(fr.task==task)].iloc[0]; tid=rq._replacements(R,r.export_id)['mean/noising/global-valid-position-mean-v1']; f=R.select(r.export_id,'trajectory_metric_features',tid,columns=None,threshold=.85,quantile=-1.); comp=R.select(r.export_id,'hub_composition',tid,threshold=.85,quantile=-1.); c=R.select(r.export_id,'components',tid,columns=['step','component','metric','value'],threshold=.85); ty=R.select(r.export_id,'inventory',tid,columns=['component','site']).drop_duplicates('component').set_index('component').site
    old={k:dict(zip(g.type,g['count'])) for k,g in comp.groupby(['metric','step'])}
    for (m,s),g in c.groupby(['metric','step']):
        v=g.set_index('component').value; H=hub_set(v,-1.); new=ty.reindex(sorted(H)).value_counts().to_dict(); o=np.sort(v.to_numpy())[::-1]
        if new==old.get((m,s),{}): same+=1
        elif 0<len(H)<len(o) and np.isclose(o[len(H)-1],o[len(H)],rtol=1e-12,atol=0) and len(H)==sum(old[m,s].values()): tie+=1
        else: other+=1
print('hub sets with the same types',same,'different, same size and tied at the cut',tie,'different for another reason',other)
