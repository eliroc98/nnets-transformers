"""Independent check of network_lead.py: progress, smoothing, running maximum and first checkpoints recomputed with plain loops. usage: verify_lead.py ROOT"""
import sys,math,statistics as st,numpy as np,pandas as pd; from pathlib import Path
R=Path(sys.argv[1])/'configurations'; T=pd.read_csv(R/'network_lead.csv'); worst=0; n=0
for c,t in T.groupby('configuration'):
    s=pd.read_parquet(R/c/'graph_series.parquet'); p=pd.read_parquet(R/c/'graph_phases.parquet'); fast={(a,b) for a,b in p[p.kind=='Fast rise'][['task','model']].itertuples(index=False)}; M=[m for m in s if m not in ('step','score','task','model')]; mu={m:s[m].mean() for m in M}; sd={m:s[m].std() for m in M}; M=[m for m in M if sd[m]>1e-12]; lead={}
    for k,q in s.groupby(['task','model']):
        if k not in fast: continue
        q=q.sort_values('step'); steps=[max(v,.5) for v in q.step]; X=[[(v-mu[m])/sd[m] for m,v in zip(M,r)] for r in q[M].to_numpy()]; Y=[[v] for v in q.score]; reach=[]
        for Z in (X,Y):
            a=[sum(r[j] for r in Z[:5])/5 for j in range(len(Z[0]))]; b=[sum(r[j] for r in Z[-20:])/20 for j in range(len(Z[0]))]; d=[y-x for x,y in zip(a,b)]; w=[sum((v-x)*e for v,x,e in zip(r,a,d))/sum(e*e for e in d) for r in Z]
            sm=[st.median(w[max(i-1,0):i+2]) for i in range(len(w))]; reach.append([next(steps[i] for i in range(len(sm)) if max(sm[:i+1])>=l-1e-9) for l in t.level])
        lead[k]=[math.log2(y/x) for x,y in zip(*reach)]
    for i,m in enumerate(t['median']): v=st.median(q[i] for q in lead.values()); worst=max(worst,abs(v-m)); n+=1
    assert len(lead)==t.settings.iloc[0]
print('largest difference of',n,'median leads:',worst)
