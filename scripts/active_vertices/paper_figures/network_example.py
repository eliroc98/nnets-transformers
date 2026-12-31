"""Figure: network of IOI, Pythia-1B, global mean .50 over training, and graph against score. usage: network_example.py ARTIFACTS OUT.pdf"""
import sys,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from nnets_transformer.phases.lead import progress
O=Path(sys.argv[1]); f=O/'configurations/global-mean_0.50'; plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
s=pd.read_parquet(f/'graph_series.parquet'); w=progress(s); h=pd.read_parquet(f/'graph_phases.parquet').drop_duplicates(['task','model','phase']); at=lambda d:d[(d.task=='ioi')&(d.model=='pythia-1b')]
q,p,ph=at(s),at(w),at(h).sort_values('phase'); C={'Start':'#2a78d6','Fast rise':'#eb6834','Slow rise':'#1baf7a','Plateau':'#eda100','Fall':'#e87ba4'}
turn=[c for c in s if 'churn' in c]; print(turn); x=lambda v:np.maximum(np.asarray(v,float),.5)
V=[('Edges per vertex',q.edges_per_node),('Betweenness / chance (mean)',q['betweenness / chance (mean)']),('Hub turnover (mean)',q[turn].mean(axis=1)),('MLPs among in-strength hubs',q['hub comp: in_strength/mlp.post'])]
fig,ax=plt.subplots(2,3,figsize=(7.2,4),sharex=True); A=ax.ravel()
def shade(a):
    for r in ph.itertuples(): a.axvspan(x(r.first_step),x(r.end_step),color=C[r.kind],alpha=.16,lw=0)
    a.set_xscale('log'); a.set_xticks([.5,8,512,1e4,1.43e5],['0','8','512','10k','143k']); a.minorticks_off(); a.set_xlim(.5,1.43e5); a.grid(axis='y',color='#e8e8ee',lw=.6); a.set_axisbelow(True)
A[0].plot(x(q.step),q.score,color='#14110f',lw=1.4); A[0].set_title('(a) $P$(correct)',loc='left',fontsize=8.5); shade(A[0])
for a,(t,y),l in zip(A[1:5],V,'bcde'): a.plot(x(q.step),y,color='#3f2391',lw=1.2); a.set_title(f'({l}) {t}',loc='left',fontsize=8); shade(a); print(t,{int(k):round(float(y[q.step==k].iloc[0]),2) for k in (0,8,64,512,1000,2000,4000,10000,50000,143000)},'last 20',round(float(y.iloc[-20:].mean()),2))
a=A[5]; a.plot(x(p.step),p.graph,color='#3f2391',lw=1.3,label='network'); a.plot(x(p.step),p.way,color='#c4600c',lw=1.3,label='performance'); a.set_yticks([0,.5,1],['0%','50%','100%']); a.legend(frameon=False,fontsize=7,loc='upper left',handlelength=1.2); a.set_title('(f) Way from start to end',loc='left',fontsize=8.5); shade(a)
for a in ax[1]: a.set_xlabel('training step')
fig.legend([plt.Rectangle((0,0),1,1,color=C[k],alpha=.35) for k in ph.kind.unique()],ph.kind.unique(),loc='lower center',ncol=5,frameon=False,fontsize=7.5); fig.tight_layout(rect=(0,.05,1,1)); fig.savefig(sys.argv[2]); fig.savefig(sys.argv[2].replace('.pdf','.png'),dpi=170)
print(ph[['kind','first_step','end_step']].to_string()); print(p.set_index('step').loc[[0,64,256,512,1000,2000,4000,10000],['graph','way']].round(2).T.to_string())
for n in ('global-mean_0.50','position-mean_0.95','resampled-donor_0.90'):
    z=pd.read_parquet(O/'configurations'/n/'graph_series.parquet'); g=z.groupby(['task','model']); print(n,{k:round(float(z[z.step.between(a,b)].groupby(['task','model']).edges_per_node.mean().median()),2) for k,(a,b) in dict(start=(0,8),rise=(1000,3000),end=(124000,143000)).items()})
