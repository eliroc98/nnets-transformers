"""inputs/active_positive against inputs/active: non-hub columns identical; hub columns differ only where zero-valued hubs were dropped. Compares the empty betweenness sets with empty_hubs.csv. usage: verify_hub_inputs.py MAIN"""
import sys,glob,pickle,numpy as np,pandas as pd; from pathlib import Path
N=Path(sys.argv[1])/'artifacts/active-vertices-20261230'; e=pd.read_csv(N/'empty_hubs.csv'); e['z']=e.elbow_hubs-e.positive_hubs; SH={'mean/noising/global-valid-position-mean-v1':'global mean','mean/noising/position-aligned-example-mean-v1':'position mean','donor/noising/resample':'resampled donor'}
E={k:q for k,q in e.groupby(['rep','task','model'])}; bad=dict(other=0,embed=0,empty=0,unexplained=0,gaps=0); ch=tot=0; F=glob.glob(str(N/'inputs/active/*.pkl'))
for f in F:
    a=pickle.load(open(f,'rb')); b=pickle.load(open(f.replace('/active/','/active_positive/'),'rb')); assert (a['task'],a['model'],a['rep'])==(b['task'],b['model'],b['rep']) and set(a['D'])==set(b['D'])
    q=E[SH[a['rep']],a['task'],a['model'].split('/')[-1]]
    for t in a['D']:
        x,y=a['D'][t]['X'],b['D'][t]['X']; o=[c for c in x if not c.startswith('hub ')]; bad['other']+=[c for c in y if not c.startswith('hub ')]!=o or not x[o].equals(y[o])
        w=q[np.isclose(q.threshold,t)]
        if not len(w): continue
        for m,v in w.groupby('metric'):
            v=v.set_index('step').reindex(x.index); c=[k for k in {*x,*y} if k.startswith(f'hub comp: {m}/')]; u,z=(d.reindex(columns=c).fillna(0).to_numpy() for d in (x,y)); d=np.abs(u-z).max(1,initial=0)>1e-12; ch+=d.sum(); tot+=len(d)
            bad['unexplained']+=int((d&(v.z==0).to_numpy()).sum()); bad['empty']+=int(((z.sum(1)==0)!=(v.positive_hubs==0).to_numpy()).sum()); bad['gaps']+=0 if m=='betweenness' else int((v.positive_hubs==0).sum())
            if m=='betweenness': bad['embed']+=int(z[:,[i for i,k in enumerate(c) if 'embed' in k]].sum()>0)
print(len(F),'files; problems',bad,'| compositions changed',ch,'of',tot)
