"""Solid cuts: found in at least 80% of the method variants and of the noise draws. usage: solid.py MAIN"""
import sys,json,pandas as pd
from folders import results
O=results(sys.argv[1]); C=json.load(open(O+'/cuts.json')); k=['task','model','at','step','kind']
m,n=(pd.read_csv(f'{O}/robustness/{f}.csv').groupby(k).found.mean() for f in ('method','noise')); d=pd.concat([m.rename('method'),n.rename('noise')],axis=1).reset_index(); d['solid']=(d.method>=.8)&(d.noise>=.8)
used={(c['task'],c['model'],t['at']) for c in C for t in c['transitions'] if t['kind']!='merged'}; assert used==set(zip(d.task,d.model,d['at'])),(len(used),len(d))
d.to_csv(O+'/robustness/cuts.csv',index=False); print(len(d),'solid',d.solid.sum()); print(d.assign(early=d.step<=8000).groupby(['kind','early']).solid.agg(['sum','size'])); print(d[~d.solid].round(2).to_string())
s=pd.read_csv(O+'/settings.csv'); print(s.kind.value_counts().to_dict(),s.strong.sum(),s[s.kind!='learned'][['task','model','kind']].values.tolist())
