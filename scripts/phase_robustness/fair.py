"""Without the two methods used as they are (their prices were not set on held-out sizes). Paired by setting, standard error over sizes. usage: fair.py MAIN"""
import os,io,contextlib,numpy as np,pandas as pd
with contextlib.redirect_stdout(io.StringIO()): exec(open(os.path.dirname(os.path.abspath(__file__))+'/decide.py').read())
S=pd.read_csv(H+'/simulated.csv')
for k,d in R.groupby('score'):
    print('##',k); print(table(d[~d.method.str.contains(' as ')],'surprise').head(5).round(3).to_string())
    w=d.pivot_table(index=['task','model'],columns='method',values='surprise')
    for a in ('6 as it is now','6 Connected, own noise'):
        q=(w['2 Level, own noise']-w[a]); m=q.groupby('model').mean(); t=q.groupby('task').mean().round(3).to_dict(); rng=np.random.default_rng(0); b=[m.sample(10,replace=True,random_state=int(i)).mean() for i in range(2000)]; print(a,'ahead of 2 by',q.mean().round(3),'95%',np.quantile(b,[.025,.975]).round(3),'sizes ahead',(m>0).sum(),t)
    c=d.pivot(index=['task','model'],columns='method',values='at').fillna(''); print('same cuts, as now vs new price:',(c['6 as it is now']==c['6 Connected, own noise']).sum(),'of',len(c))
q=S[S.noise=='even']; print(q[q.curve.isin(['Flat','Steady rise'])].pivot_table(index='method',columns='curve',values='extra').round(2)); print(q[~q.curve.isin(['Flat','Steady rise'])].groupby('method')[['found','extra','off']].mean().round(2))
