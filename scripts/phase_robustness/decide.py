"""The rule fixed beforehand, applied to heldout.csv. usage: decide.py MAIN"""
import sys,numpy as np,pandas as pd
from folders import fits
H=fits(sys.argv[1]); R=pd.read_csv(H+'/heldout.csv'); pd.set_option('display.width',240)
b=R[(R.score=='P(correct)')&R.task.isin(['greater_than','sva'])].assign(score='Task score'); R=pd.concat([R,b])  # same curve in both scores
R['surprise']=(R['surprise 3']+R['surprise 12'])/2; R['typical']=(R['median 3']+R['median 12'])/2; R['error']=(R['error 3']+R['error 12'])/2
def table(d,c):
    w=d.pivot_table(index=['task','model'],columns='method',values=c); best=w.mean().idxmin(); q=w.sub(w[best],axis=0); z=q.groupby('model').mean(); se=z.std()/len(z)**.5
    return pd.DataFrame({c:w.mean(),'behind':q.mean(),'se':se,'better than best in':(q<0).sum(),'tied':q.mean()<=se.where(se>0,0)+1e-12,'stable':d.groupby('method').stable.mean(),'cuts':d.groupby('method').cuts.mean()}).sort_values(c)
for k,d in R.groupby('score'):
    for c in ('surprise','surprise 3','surprise 12','typical','error'): print('\n##',k,c); print(table(d,c).round(3).to_string())
    print('\nper task'); print(d.pivot_table(index='task',columns='method',values='surprise').round(2).T.to_string())
