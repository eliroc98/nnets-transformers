"""Small multiples: every checkpoint on the first two principal components, and the smoothed path coloured by phase. Columns: tasks, rows: model sizes;
last column: average over tasks, last row: average over sizes, corner: over everything. One PCA of all settings and the same axes everywhere; all checkpoints
coloured by phase, those of other settings pale; larger points for larger models. Averages use the steps that every setting has, and the colour of the phase most settings are in. usage: paths.py ARTIFACTS OUT_FOLDER [NAME]"""
import sys,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
from nnets_transformer.dashboard import rq
from nnets_transformer.phases.between import principal
from nnets_transformer.phases.between_page import majority,window
O=Path(sys.argv[1]); D=Path(sys.argv[2]); N=sys.argv[3] if sys.argv[3:] else 'global-mean_0.50'; f=O/'configurations'/N; K={'Start':'#2a78d6','Fast rise':'#eb6834','Slow rise':'#1baf7a','Plateau':'#eda100','Fall':'#e87ba4'}; GREY='#8d8a84'; ink='#14110f'
x=pd.read_parquet(f/'graph_series.parquet').reset_index(drop=True); c=pd.read_parquet(f/'graph_checkpoints.parquet').reset_index(drop=True); assert (x.step==c.step).all() and (x.task==c.task).all() and (x.model==c.model).all()
names=[n for n in x if n not in('step','score','task','model')]; tasks=sorted(x.task.unique(),key=rq.task_key); models=sorted(x.model.unique(),key=rq.model_size_key); label={'induction':'Induction','ioi':'IOI','greater_than':'Greater-than','sva':'SVA','gendered_pronoun':'Pronouns'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'text.color':ink})
p,share,_=principal(x[names].to_numpy(float)); p=p[:,:2]
if p[(c.kind=='Start').to_numpy(),0].mean()>0: p[:,0]*=-1
c=c[['task','model','step','kind']].assign(u=p[:,0],v=p[:,1]); lo,hi=p.min(0),p.max(0); g=.03*(hi-lo)
size=dict(zip(models,np.linspace(1,7,len(models)))); c['z']=c.model.map(size); c['col']=c.kind.map(K).fillna(GREY); c['o']=np.random.default_rng(0).permutation(len(c)); c=c.sort_values(['task','model','step']); mix=c.sort_values('o')
nr,nc=len(models)+1,len(tasks)+1; F=plt.figure(figsize=(7.2,9.6)); gs=F.add_gridspec(nr+1,nc+1,width_ratios=[1]*(nc-1)+[.1,1],height_ratios=[1]*(nr-1)+[.1,1],wspace=.05,hspace=.07); ends=[]
for i,m in enumerate([*models,None]):
    for j,t in enumerate([*tasks,None]):
        a=F.add_subplot(gs[i+(m is None),j+(t is None)]); q=c[((c.task==t)|(t is None))&((c.model==m)|(m is None))]; alone=m is not None and t is not None
        a.scatter(mix.u,mix.v,s=mix.z*.6,c=mix.col,alpha=np.where(mix.kind=='Start',.09,.022),lw=0,rasterized=True); d=q.sort_values('o')
        a.scatter(d.u,d.v,s=d.z*(1.3 if alone else 1),c=d.col,alpha=.6 if alone else .4,lw=0,rasterized=True)
        n=q.groupby('step').size(); steps=n[n==n.max()].index; w=q.groupby('step')[['u','v']].mean().loc[steps].to_numpy(); w=np.array([w[window(k,len(w))].mean(0) for k in range(len(w))]); col=[K.get(k,GREY) for k,_ in majority(q,list(steps),alone)]
        assert n.max()==len(q[['task','model']].drop_duplicates()); thick=1 if alone else 1.45
        a.plot(*w.T,color=ink,lw=2*thick,solid_joinstyle='round',solid_capstyle='round',zorder=3)
        for k in range(len(w)-1): a.plot(*w[k:k+2].T,color=col[k],lw=1.1*thick,solid_capstyle='round',zorder=4)
        a.scatter(*w[0],s=13*thick,color='white',edgecolor=ink,lw=.8,zorder=5); a.scatter(*w[-1],s=13*thick,color=ink,lw=0,zorder=5); ends.append(dict(model=m or 'all',task=t or 'all',steps=len(steps),end=w[-1][1]/(hi-lo)[1],turn=w[:,0].max()))
        a.set_xticks([]); a.set_yticks([]); [z.set(color='#cfcabd' if alone else '#6b6459',lw=.6 if alone else .9) for z in a.spines.values()]; a.set_xlim(lo[0]-g[0],hi[0]+g[0]); a.set_ylim(lo[1]-g[1],hi[1]+g[1])
        if i==0: a.set_title(label[t] if t else 'All tasks',fontsize=8.5,weight=None if t else 'bold')
        if j==0: a.set_ylabel(m.replace('pythia-','').upper() if m else 'All\nsizes',rotation=0,ha='right',va='center',fontsize=8.5,labelpad=5,weight=None if m else 'bold')
H=[plt.Line2D([],[],color=v,lw=3) for v in [*K.values(),GREY]]+[plt.Line2D([],[],marker='o',ls='',mfc='white',mec=ink,ms=4),plt.Line2D([],[],marker='o',ls='',color=ink,ms=4)]; F.legend(H,[*K,'Transition zone','first step','last step'],loc='lower center',ncol=8,frameon=False,fontsize=7,handlelength=1.1,columnspacing=1,bbox_to_anchor=(.5,.055))
F.legend([plt.Line2D([],[],marker='o',ls='',color=GREY,mec='none',ms=1.5*(1.3*size[m])**.5) for m in models],[m.replace('pythia-','').upper() for m in models],loc='lower center',ncol=len(models),frameon=False,fontsize=7,handletextpad=.1,columnspacing=1,bbox_to_anchor=(.5,.035))
F.text(.5,.093,f'component 1 ({share[0]:.0%})',ha='center',fontsize=8); F.text(.035,.5,f'component 2 ({share[1]:.0%})',rotation=90,va='center',fontsize=8)
F.savefig(D/'paths.pdf',dpi=300,bbox_inches='tight'); F.savefig(D/'paths.png',dpi=130,bbox_inches='tight')
E_=pd.DataFrame(ends); print(E_.pivot(index='model',columns='task',values='end').loc[[*models,'all'],[*tasks,'all']].round(2).to_string()); print('steps shared by all settings',E_.steps.iloc[-1])
part=lambda y,by:y.groupby(by).transform('mean').var()/y.var(); z=E_[(E_.model!='all')&(E_.task!='all')]; print('end height explained by size',round(part(z.end,z.model),2),'by task',round(part(z.end,z.task),2))
# distance between the paths of two settings at the same step, relative to the average spread
W={k:q.set_index('step')[['u','v']] for k,q in c.groupby(['task','model'])}; d=[]
for i,(a,x1) in enumerate(W.items()):
    for b,x2 in list(W.items())[i+1:]: s=x1.index.intersection(x2.index); d.append(('same size' if a[1]==b[1] else 'same task' if a[0]==b[0] else 'neither',np.linalg.norm(x1.loc[s].to_numpy()-x2.loc[s].to_numpy(),axis=1).mean()))
print(pd.DataFrame(d,columns=['pair','distance']).groupby('pair').distance.mean().round(2).to_dict())
