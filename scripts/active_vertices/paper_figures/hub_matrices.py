"""Jaccard overlap of the hubs between every two checkpoints. hub_matrices: tasks x model sizes with averages in the margins, sending hubs above the diagonal,
receiving hubs below. hub_matrices_centralities: average over all settings for each centrality. usage: hub_matrices.py ARTIFACTS OUT_FOLDER [NAME]"""
import sys,pickle,numpy as np,pandas as pd,matplotlib,warnings; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap
from nnets_transformer.dashboard import rq
warnings.filterwarnings('ignore'); O=Path(sys.argv[1]); D=Path(sys.argv[2]); N=sys.argv[3] if sys.argv[3:] else 'global-mean_0.50'
K={'Start':'#2a78d6','Fast rise':'#eb6834','Slow rise':'#1baf7a','Plateau':'#eda100','Fall':'#e87ba4'}; GREY='#8d8a84'; ink='#14110f'; CM=LinearSegmentedColormap.from_list('v',['#fdf8f4','#f6cdb8','#e07a5f','#a8262b','#4a0713']); CM.set_bad('#e4e1da')
Z=pickle.load(open(O/f'hubs/{N}_elbow_matrices.pkl','rb')); c=pd.read_parquet(O/'configurations'/N/'graph_checkpoints.parquet')[['task','model','step','kind']]; SEND=['out_strength','closeness_out']; REC=['in_strength','closeness_in','pagerank']
tasks=sorted({k[0] for k in Z},key=rq.task_key); models=sorted({k[1] for k in Z},key=rq.model_size_key); label={'induction':'Induction','ioi':'IOI','greater_than':'Greater-than','sva':'SVA','gendered_pronoun':'Pronouns'}
common=sorted(set.intersection(*(set(z['steps']) for z in Z.values()))); pos=lambda s:np.cbrt(np.asarray(s,float)); TI=[0,1000,10000,50000,150000]; TL=['0','1k','10k','50k','150k']
def pick(z,ms,steps): i=[z['steps'].index(s) for s in steps]; return np.nanmean([z[m][np.ix_(i,i)] for m in ms],0)
def edges(s): p=pos(s); m=(p[1:]+p[:-1])/2; return np.r_[p[0],m,p[-1]]
def phase(keys,steps): q=c[[k in keys for k in zip(c.task,c.model)]]; q=q[q.step.isin(steps)]; return q.groupby('step').kind.agg(lambda v:v.mode()[0]).reindex(steps)
def panel(a,x,steps,keys,strip=True):
    e=edges(steps); im=a.pcolormesh(e,e,x,cmap=CM,vmin=0,vmax=1,rasterized=True); L=e[-1]; w=.055*L; ph=phase(keys,steps)
    if strip:
        for i,k in enumerate(ph): a.add_patch(plt.Rectangle((e[i],-w),e[i+1]-e[i],w*.8,color=K.get(k,GREY),lw=0)); a.add_patch(plt.Rectangle((-w,e[i]),w*.8,e[i+1]-e[i],color=K.get(k,GREY),lw=0))
    a.set_xlim(-w,L); a.set_ylim(-w,L); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([]); [z.set_visible(False) for z in a.spines.values()]; return im
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'text.color':ink})
def two(keys,steps): u=np.nanmean([pick(Z[k],SEND,steps) for k in keys],0); r=np.nanmean([pick(Z[k],REC,steps) for k in keys],0); x=np.tril(u,-1)+np.triu(r,1); np.fill_diagonal(x,np.nan); return x   # rows are the vertical axis, pointing up: row > column is above the diagonal = sending
F=plt.figure(figsize=(7.2,11.4)); gs=F.add_gridspec(len(models)+2,len(tasks)+2,width_ratios=[1]*len(tasks)+[.08,1],height_ratios=[1]*len(models)+[.08,1],wspace=.06,hspace=.06)
for i,m in enumerate([*models,None]):
    for j,t in enumerate([*tasks,None]):
        a=F.add_subplot(gs[i+(m is None),j+(t is None)]); ks=[(u,v) for u in tasks for v in models if t in(None,u) and m in(None,v)]; st=Z[ks[0]]['steps'] if len(ks)==1 else common; im=panel(a,two(ks,st),st,ks)
        if i==0: a.set_title(label[t] if t else 'All tasks',fontsize=8.5,weight=None if t else 'bold')
        if j==0: a.set_ylabel(m.replace('pythia-','').upper() if m else 'All\nsizes',rotation=0,ha='right',va='center',fontsize=8.5,labelpad=5,weight=None if m else 'bold')
        if m is None: a.set_xticks(pos(TI)); a.set_xticklabels(TL,fontsize=5.5); a.tick_params(length=2,pad=1)
        if t is None: a.yaxis.tick_right(); a.set_yticks(pos(TI)); a.set_yticklabels(TL,fontsize=5.5); a.tick_params(length=2,pad=1)
F.text(.5,.088,'training step (compressed scale)',ha='center',fontsize=8); cb=F.colorbar(im,cax=F.add_axes([.14,.066,.2,.009]),orientation='horizontal'); cb.set_label('Jaccard overlap of the hubs',fontsize=7,labelpad=2); cb.ax.tick_params(labelsize=6,length=2); cb.outline.set_visible(False)
F.legend([plt.Line2D([],[],color=v,lw=3) for v in [*K.values(),GREY]],[*K,'Transition zone'],loc='center left',ncol=3,frameon=False,fontsize=7,handlelength=1.1,columnspacing=1,bbox_to_anchor=(.38,.064)); F.text(.9,.066,'above the diagonal:\nsending hubs\nbelow: receiving hubs',ha='right',va='center',fontsize=7)
F.savefig(D/'hub_matrices.pdf',dpi=300,bbox_inches='tight'); F.savefig(D/'hub_matrices.png',dpi=130,bbox_inches='tight')
F,A=plt.subplots(1,6,figsize=(7.2,1.75),gridspec_kw=dict(wspace=.08))
for a,(n,m) in zip(A,(('Out-strength','out_strength'),('Out-closeness','closeness_out'),('Betweenness','betweenness'),('In-strength','in_strength'),('In-closeness','closeness_in'),('PageRank','pagerank'))):
    im=panel(a,np.nanmean([pick(z,[m],common) for z in Z.values()],0),common,list(Z)); a.set_title(n,fontsize=8); a.set_xticks(pos([1000,10000,50000])); a.set_xticklabels(['1k','10k','50k'],fontsize=5.5); a.tick_params(length=2,pad=1)
cb=F.colorbar(im,ax=A,fraction=.012,pad=.01); cb.ax.tick_params(labelsize=6,length=2); cb.outline.set_visible(False); F.text(.5,.06,'training step (compressed scale)',ha='center',fontsize=7)
F.savefig(D/'hub_matrices_centralities.pdf',dpi=300,bbox_inches='tight'); F.savefig(D/'hub_matrices_centralities.png',dpi=150,bbox_inches='tight')
# numbers for the text: overlap with the final checkpoints (last 20), and inside the last 20
R=[]
for (t,m),z in Z.items():
    s=np.array(z['steps'])
    for g,ms in (('send',SEND),('between',['betweenness']),('receive',REC)):
        x=pick(z,ms,list(s)); np.fill_diagonal(x,np.nan)
        for q in (0,512,1000,2000,5000,10000,20000,50000,100000): 
            if q in s: R.append(dict(g=g,step=q,model=m,last=np.nanmean(x[list(s).index(q),-20:]),next=x[list(s).index(q),list(s).index(q)+1]))
R=pd.DataFrame(R); print('overlap with last 20 checkpoints\n',R.groupby(['g','step'])['last'].mean().unstack().round(2).to_string(),'\noverlap with the next checkpoint\n',R.groupby(['g','step']).next.mean().unstack().round(2).to_string())
