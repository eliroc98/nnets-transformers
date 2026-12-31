"""Which types of component are hubs, per kind of phase. Every layer has one component of each of 7 types, so 1/7 = 14% is an even share. usage: types.py ARTIFACTS"""
import sys,numpy as np,pandas as pd; from pathlib import Path
O=Path(sys.argv[1]); pd.set_option('display.width',250); K=['Start','Fast rise','Slow rise','Plateau','Fall']; TY=['attn.q','attn.rot_q','attn.k','attn.rot_k','attn.v','attn.z','mlp.post']; CE=['out_strength','closeness_out','betweenness','in_strength','closeness_in','pagerank']; N=['global-mean_0.50','position-mean_0.95','resampled-donor_0.90']; tops={}
for n in N:
    f=O/'configurations'/n; x=pd.read_parquet(f/'graph_series.parquet').reset_index(drop=True).join(pd.read_parquet(f/'betweenness_hubs.parquet')); c=pd.read_parquet(f/'graph_checkpoints.parquet').reset_index(drop=True); L=[]
    for m in CE:
        q=x.reindex(columns=[f'hub comp: {m}/{t}' for t in TY],fill_value=0.).set_axis(TY,axis=1); q['embed']=1-q.sum(axis=1,min_count=7); L.append(q.assign(metric=m,task=c.task,model=c.model,kind=c.kind))
    d=pd.concat(L); d=d[d.kind.isin(K)]; s=d.groupby(['metric','kind','model','task'])[TY+['embed']].mean(); a=s.groupby(['metric','kind']).mean().reindex(pd.MultiIndex.from_product([CE,K])); tops[n]=a
    print('\n########',n); print(a.round(2).to_string())
    if n==N[0]:
        print('\nby size, plateau+slow rise'); print(s[s.index.get_level_values('kind').isin(['Slow rise','Plateau'])].groupby(['metric','model']).mean().round(2).loc[CE].to_string())
        v=s.reset_index(); v=v[v.kind.isin(['Slow rise','Plateau'])].groupby(['metric','model','task'])[TY].mean(); part=lambda by:(v.groupby(['metric',by]).transform('mean').groupby('metric').var()/v.groupby('metric').var()); print('\nvariance explained by size'); print(part('model').round(2).loc[CE].to_string()); print('by task'); print(part('task').round(2).loc[CE].to_string())
for k in ('Start','Slow rise'): print('\nmost frequent types',k); print(pd.DataFrame({n:tops[n].xs(k,level=1).apply(lambda r:', '.join(f'{t} {r[t]:.2f}' for t in r.sort_values(ascending=False).index[:3]),axis=1) for n in N}).to_string())
