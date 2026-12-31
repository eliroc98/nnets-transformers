"""Sending (out-strength, closeness-out) against receiving (in-strength, closeness-in, PageRank) hubs and betweenness, all configurations and both hub rules. usage: table.py ARTIFACTS"""
import sys,numpy as np,pandas as pd
O=sys.argv[1]; G={'out_strength':'send','closeness_out':'send','in_strength':'receive','closeness_in':'receive','pagerank':'receive','betweenness':'between'}; R=[]; pd.set_option('display.width',250); pd.set_option('display.max_columns',40); rng=np.random.default_rng(0)
def f(a): return (a.between.mean()-a.chance.mean())/(a.inside.mean()-a.chance.mean())
for n in ('global-mean_0.50','position-mean_0.95','resampled-donor_0.90'):
    for s in ('_elbow',''):
        b=pd.read_parquet(f'{O}/hubs/{n}{s}_between.parquet').dropna(subset=['between','inside','chance']); b['g']=b.metric.map(G); r=dict(conf=n,rule=s or '95th')
        for a_,b_,t in (('Start','Fast rise','S>F'),('Fast rise','Slow rise','F>Sl'),('Slow rise','Plateau','Sl>P')):
            for g in ('send','between','receive'):
                for own in (True,False):
                    q=b[(b.j==b.i+1)&(b.a==a_)&(b.b==b_)&(b.g==g)&(b.own==own)].groupby(['model','task'])[['between','inside','chance']].mean().groupby('model').mean(); r[f'{t} {g}'+('' if own else ' swap')]=round(f(q),2)
                    if own and n.startswith('global') and s: v=[f(q.iloc[rng.integers(len(q),size=len(q))]) for _ in range(2000)]; print(t,g,round(f(q),2),np.quantile(v,[.025,.975]).round(2))
        x=pd.read_parquet(f'{O}/hubs/{n}{s}_final.parquet').dropna(subset=['found']); x['g']=x.metric.map(G); y=x.groupby(['step','g'])[['found','chance']].mean(); 
        for st in (512,1000,5000,20000): 
            for g in ('send','receive'): r[f'final@{st} {g}']='%.2f/%.2f'%tuple(y.loc[(st,g)])
        z=pd.read_parquet(f'{O}/hubs/{n}{s}_tasks.parquet'); z=z[z.kind!='']; z=z.groupby(['kind','model'])[['same','chance','next']].mean().groupby('kind').mean(); 
        for k in ('Start','Fast rise','Plateau'): r[f'tasks {k}']='%.2f/%.2f/%.2f'%tuple(z.loc[k])
        r['finals']=round(x.groupby(['model','task','metric']).finals.first().groupby('model').mean().mean(),1); R.append(r)
print(pd.DataFrame(R).set_index(['conf','rule']).T.to_string())
x=pd.read_parquet(f'{O}/hubs/global-mean_0.50_elbow_final.parquet'); print(x.groupby('model').hubs.mean().round(1).to_dict())
