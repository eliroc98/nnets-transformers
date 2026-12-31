"""How much of the way from initialisation to the last 20 checkpoints do sending and receiving hubs cover by each step? Settings are paired, intervals resample model sizes. usage: hub_timing.py ROOT"""
import sys,pickle,numpy as np,pandas as pd; N=sys.argv[1]; G={'send':['out_strength','closeness_out'],'receive':['in_strength','closeness_in','pagerank']}; rng=np.random.default_rng(0)
for p,n in ((N+'/../phases-first-20261229','global-mean_0.85'),(N+'/old_hub_rule','global-mean_0.65'),(N,'global-mean_0.50'),(N,'position-mean_0.95'),(N,'resampled-donor_0.90')):
    Z=pickle.load(open(f'{p}/hubs/{n}_elbow_matrices.pkl','rb')); R=[]
    for (t,m),z in Z.items():
        s=list(z['steps'])
        for g,ms in G.items():
            x=np.nanmean([z[k] for k in ms],0).astype(float); np.fill_diagonal(x,np.nan); f=np.nanmean(x[:,-20:],1); end=np.nanmean(f[-20:]); R+=[dict(model=m,task=t,g=g,step=q,way=(f[s.index(q)]-f[0])/(end-f[0])) for q in (1000,2000,5000,20000)]
    R=pd.DataFrame(R).pivot_table(index=['model','task','step'],columns='g',values='way').reset_index(); R['d']=R.receive-R.send; o=[]
    for q,x in R.groupby('step'):
        y=x.groupby('model')[['send','receive','d']].mean(); b=[y.d.iloc[rng.integers(0,len(y),len(y))].mean() for _ in range(2000)]; o.append(f"step {q}: send {y.send.mean():.2f} receive {y.receive.mean():.2f} difference {y.d.mean():.2f} [{np.percentile(b,2.5):.2f}, {np.percentile(b,97.5):.2f}], receive ahead in {int((x.d>0).sum())} of {len(x)}")
    print(n,'(all components, old rule)' if '0.85' in n else '(active, old hub rule)' if '0.65' in n else ''); print('  '+'\n  '.join(o))
