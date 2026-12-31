"""Summary of run.py. Averages first within a setting, then within a size; 95% intervals from drawing sizes again. usage: summary.py ARTIFACTS NAME"""
import sys,numpy as np,pandas as pd
O,N=sys.argv[1:3]; pd.set_option('display.width',240); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',200); K=['Start','Fast rise','Slow rise','Plateau','Fall']; rd=lambda n:pd.read_parquet(f'{O}/hubs/{N}_{n}.parquet')
rng=np.random.default_rng(0)
def ci(v):
    v=v.dropna().to_numpy(); m=v[rng.integers(len(v),size=(2000,len(v)))].mean(1); return f'{v.mean():.2f} [{np.quantile(m,.025):.2f},{np.quantile(m,.975):.2f}]'
B=rd('between'); B=B[B[['between','inside','chance']].notna().all(axis=1)]; U=[('Start','Fast rise'),('Fast rise','Slow rise'),('Slow rise','Plateau'),('Fast rise','Plateau')]
def kept(q,by):  # ratio of averages, because single ratios are unstable
    a=q.groupby(by+['model','task'])[['between','inside','chance']].mean().groupby(by+['model']).mean(); a['kept']=(a.between-a.chance)/(a.inside-a.chance); return a
print('########',N,'\n## consecutive phases: overlap between, inside, chance; kept = share of the overlap beyond chance that remains')
c=B[B.j==B.i+1]; r=[]
for s in U:
    for m in ['all',*sorted(c.metric.unique())]:
        q=c[(c.a==s[0])&(c.b==s[1])&((c.metric==m)|(m=='all'))]; o=kept(q[q.own],[]); w=kept(q[~q.own],[]); f=lambda a:(a.between.mean()-a.chance.mean())/(a.inside.mean()-a.chance.mean())
        r.append(dict(step=' > '.join(s),metric=m,n=q[q.own].groupby(['task','model']).ngroups,between=ci(o.between),inside=round(o.inside.mean(),2),chance=round(o.chance.mean(),2),kept=round(f(o),2),swapped=round(f(w),2)))
print(pd.DataFrame(r).to_string(index=False))
print('\n## start against the last phase'); z=B[(B.i==0)&B.own&(B.a=='Start')]; z=z[z.j==z.groupby(['task','model']).j.transform('max')]
for m in ['all',*sorted(z.metric.unique())]: o=kept(z[(z.metric==m)|(m=='all')],[]); print(f'{m:15} between {ci(o.between)} inside {o.inside.mean():.2f} chance {o.chance.mean():.2f}')
F=rd('final'); F=F[F.found.notna()]
print('\n## share of the final hubs that are hubs, by phase (chance: same types)')
a=F[F.kind!=''].groupby(['kind','metric','model','task'])[['found','chance']].mean().groupby(['kind','metric','model']).mean().groupby(['kind','metric']).mean().unstack('metric'); print(a.loc[K].round(2).to_string())
s=F.groupby(['step','model','metric'])[['found','chance']].mean().groupby(['step','model']).mean().groupby('step').mean(); print(s.loc[[0,8,64,256,512,1000,2000,3000,4000,5000,8000,10000,20000,50000,100000]].T.round(2).to_string())
print('checkpoints without hubs, share by metric and phase\n',rd('final').query("kind!=''").assign(none=lambda d:d.hubs==0).pivot_table(index='metric',columns='kind',values='none')[K].round(2).to_string())
W=rd('where'); W=W[W['share']>=.5]; print('\n## types of the lasting hubs (hub in at least half of the checkpoints of a phase), start and plateau/slow rise')
for k in ('Start','Fast rise','Slow rise','Plateau'): q=W[W.kind==k]; t=q.groupby(['metric','type']).size().unstack(fill_value=0); print(k); print(t.div(t.sum(axis=1),axis=0).round(2).to_string())
q=W[W.type!='embed'].groupby(['metric','kind','model']).depth.mean().groupby(['metric','kind']).agg(['mean','std']).unstack('kind'); print('\nrelative depth of lasting hubs, mean and spread over sizes'); print(q['mean'][K].round(2).to_string()); print(q['std'][K].round(2).to_string())
X=rd('tasks'); X=X[X.kind!='']; x=X.groupby(['metric','kind','model'])[['same','chance','next']].mean(); print('\n## two tasks of one model at the same checkpoint: overlap, chance, and overlap with the next checkpoint of the same task')
y=x.groupby(['metric','kind']).mean(); print(y.unstack('kind')[[(v,k) for v in ('same','chance','next') for k in K]].round(2).to_string()); print({k:{v:ci(x[v].xs(k,level='kind').groupby('model').mean()) for v in ('same','chance','next')} for k in K})
