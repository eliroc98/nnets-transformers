"""Rescaled saved values of active vertices against NetworkX on the active subgraph, and which components are active. usage: verify_direct.py MAIN"""
import sys,networkx as nx,numpy as np,pandas as pd
from nnets_transformer.analysis.graphs import centralities
from nnets_transformer.analysis.vertices import active,lowest_similarity,restrict
from nnets_transformer.dashboard import rq
from nnets_transformer.dashboard.repository import Repository
R=Repository([sys.argv[1]+'/exports/full']); fr=rq.latest_full_exports(R); out=[]
for rep,T in (('mean/noising/global-valid-position-mean-v1',.85),('mean/noising/position-aligned-example-mean-v1',.95),('donor/noising/resample',.95)):
    for model,task in (('pythia-14m','sva'),('pythia-160m','greater_than'),('pythia-1b','ioi'),('pythia-2.8b','gendered_pronoun')):
        r=fr[(fr.model.str.endswith(model))&(fr.task==task)].iloc[0]; tid=rq._replacements(R,r.export_id)[rep]; steps=[0,64,1000,5000,143000]
        c=R.select(r.export_id,'components',tid,columns=['step','component','metric','value','threshold'],threshold=T,step=steps); e=R.select(r.export_id,'edges',tid,columns=['step','source','target','similarity','strength'],step=steps); x=restrict(c,active(c,lowest_similarity(e)))
        for s in steps:
            g=nx.DiGraph(); q=e[(e.step==s)&(e.similarity<T)]; g.add_edges_from((a,b,dict(weight=w,distance=1/(w+1e-8))) for a,b,w in zip(q.source,q.target,q.strength))
            for m,v in centralities(g).items():
                a=x[(x.step==s)&(x.metric==m)].set_index('component').value; b=pd.Series(v).reindex(a.index); assert (a.isna()==b.isna()).all(); out.append(dict(rep=rep,model=model,step=s,metric=m,k=len(g),n=len(a),gap=float((a-b).abs().max()/max(b.abs().max(),1e-12))))
d=pd.DataFrame(out); print(d.groupby('metric').gap.agg(['max','median','size']).to_string()); print('networks',len(d)//6,'share of active components from',(d.k/d.n).min().round(2),'to',(d.k/d.n).max().round(2)); print(d.sort_values('gap').tail(5).to_string())
