"""hub_types: share of the hubs by component type, per centrality and kind of phase. hub_depth: chance that a component of a type and depth is a hub, in the start and afterwards.
hub_types also shows the shares over training. hub_layers_start, hub_layers_later: the same chance per layer for each model size, averaged over tasks; last row: all sizes, in fifths of the depth.
usage: hub_types.py ARTIFACTS OUT_FOLDER [NAME]"""
import sys,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from pathlib import Path; from matplotlib.colors import LinearSegmentedColormap
O=Path(sys.argv[1]); D=Path(sys.argv[2]); N=sys.argv[3] if sys.argv[3:] else 'global-mean_0.50'; f=O/'configurations'/N; ink='#14110f'
K=['Start','Fast rise','Slow rise','Plateau','Fall']; CE={'out_strength':'Out-strength','closeness_out':'Out-closeness','betweenness':'Betweenness','in_strength':'In-strength','closeness_in':'In-closeness','pagerank':'PageRank'}
# same component colours as Figure 1 (paper/figures/intro_lens.py), which avoid the phase colours; queries and keys are lighter than their rotary versions
TY={'embed':('Emb','#30343f'),'mlp.post':('MLP','#8e1b3a'),'attn.v':('V','#8a8f00'),'attn.z':('O','#b93fc6'),'attn.q':('Q','#b7abe0'),'attn.rot_q':('Q (rot)','#5638b0'),'attn.k':('K','#a3dde4'),'attn.rot_k':('K (rot)','#12a4b8')}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'text.color':ink})
x=pd.read_parquet(f/'graph_series.parquet').reset_index(drop=True).join(pd.read_parquet(f/'betweenness_hubs.parquet')); c=pd.read_parquet(f/'graph_checkpoints.parquet').reset_index(drop=True); assert (x.step==c.step).all() and (x.task==c.task).all() and (x.model==c.model).all()
from nnets_transformer.phases.app import position
F,AA=plt.subplots(2,6,figsize=(7.4,5.1),sharey=True,gridspec_kw=dict(wspace=.1,hspace=.62,height_ratios=[1.25,1])); A=AA[0]; n_set=x.groupby('step').size(); common=n_set[n_set==n_set.max()].index; print('steps shared by all settings',len(common))
for a,e,(m,n) in zip(A,AA[1],CE.items()):
    q=x.reindex(columns=[f'hub comp: {m}/{t}' for t in TY if t!='embed'],fill_value=0.).set_axis([t for t in TY if t!='embed'],axis=1); q['embed']=(1-q.sum(axis=1,min_count=7)).clip(lower=0); s=q.assign(task=c.task,model=c.model,kind=c.kind)[c.kind.isin(K)].groupby(['kind','model','task'])[list(TY)].mean().groupby('kind').mean().loc[K]; b=np.zeros(5)
    for t,(l,col) in TY.items():
        v=s[t].to_numpy(); a.bar(range(5),v,bottom=b,color=col,width=.86,edgecolor='white',lw=.5,label=l)
        for i in range(5):
            if v[i]>=.095: a.text(i,b[i]+v[i]/2,f'{v[i]*100:.0f}',ha='center',va='center',fontsize=5.8,color='white' if t in('embed','mlp.post','attn.v','attn.z','attn.rot_q','attn.rot_k') else ink)
        b+=v
    a.set_title(n,fontsize=8.5); a.set_xticks(range(5),K,rotation=55,ha='right',fontsize=7); a.set_ylim(0,1); a.tick_params(length=0); [z.set_visible(False) for z in a.spines.values()]
    y=q.assign(step=x.step).groupby('step')[list(TY)].mean().loc[common]; e.stackplot([position(v) for v in common],y.to_numpy().T,colors=[TY[t][1] for t in TY],lw=0); e.set_xlim(0,position(common[-1])); e.set_xticks([position(v) for v in (8,1000,10000)],['8','1k','10k'],fontsize=6); e.tick_params(length=2,pad=1.5); [z.set_visible(False) for z in e.spines.values()]
AA[1][0].set_yticks([0,.5,1],['0%','50%','100%'],fontsize=7); F.text(.5,.045,'training step',ha='center',fontsize=7.5); A[0].text(-.42,1.13,'(a)',transform=A[0].transAxes,weight='bold',fontsize=9); AA[1][0].text(-.42,1.06,'(b)',transform=AA[1][0].transAxes,weight='bold',fontsize=9)
A[0].set_yticks([0,.5,1],['0%','50%','100%'],fontsize=7); h,l=A[0].get_legend_handles_labels(); F.legend(h,l,loc='lower center',ncol=8,frameon=False,fontsize=7,handlelength=.9,columnspacing=.9,handletextpad=.4,bbox_to_anchor=(.5,-.02))
F.savefig(D/'hub_types.pdf',bbox_inches='tight'); F.savefig(D/'hub_types.png',dpi=150,bbox_inches='tight')
w=pd.read_parquet(O/f'hubs/{N}_elbow_where.parquet'); ph=w.groupby(['metric','task','model','kind']).phase.nunique(); w=w[(w.type!='embed')&(w['share']>0)]; L=w.groupby('model').layer.max()+1; bins=5; B=lambda d:np.minimum((d*bins+1e-9).astype(int),bins-1); size={m:np.bincount(B(np.arange(n)/(n-1)),minlength=bins) for m,n in L.items()}; print('layers',L.to_dict())
w['bin']=B(w.depth.to_numpy()); n_=pd.read_parquet(O/f'hubs/{N}_elbow_final.parquet').query('hubs>0')[['task','model','metric','kind']].drop_duplicates(); n_=n_[n_.kind.isin(K)]; T_=[t for t in TY if t!='embed']; Z={}
# `where` averages a phase; a setting can have several phases of one kind, so average over the phases of a kind first
g=w[w.kind.isin(K)].groupby(['metric','kind','task','model','type','bin']).share.sum().reset_index(); g['p']=g.share/[size[m][b] for m,b in zip(g.model,g.bin)]/ph.loc[pd.MultiIndex.from_frame(g[['metric','task','model','kind']])].to_numpy()
assert g.p.max()<=1+1e-6,g.p.max()
for m in CE:
    for k in K:
        s=n_[(n_.metric==m)&(n_.kind==k)][['task','model']].drop_duplicates(); q=g[(g.metric==m)&(g.kind==k)]; Z[m,k]=q.groupby(['type','bin']).p.sum().unstack().reindex(index=T_,columns=range(bins)).fillna(0)/len(s)
CM=LinearSegmentedColormap.from_list('n',['#f7f8fa','#b9cbdc','#5d88ab','#22496b','#0a1f33']); F,A=plt.subplots(2,6,figsize=(7.4,3.1),sharex=True,sharey=True,gridspec_kw=dict(wspace=.1,hspace=.12))
for i,(row,ks) in enumerate((('Start',['Start']),('Slow rise\nand plateau',['Slow rise','Plateau']))):
    for a,(m,n) in zip(A[i],CE.items()):
        z=np.mean([Z[m,k].to_numpy() for k in ks],0); im=a.imshow(z,cmap=CM,vmin=0,vmax=1,aspect='auto'); print(row.split()[0],n); print(pd.DataFrame(z,T_).round(2).to_string(header=False))
        if i==0: a.set_title(n,fontsize=8.5)
        a.set_xticks([0,4],['first','last'],fontsize=6.5); a.set_yticks(range(7),[TY[t][0] for t in T_],fontsize=7); a.tick_params(length=0); [q.set_visible(False) for q in a.spines.values()]; a.set_xticks(np.arange(.5,4),minor=True); a.set_yticks(np.arange(.5,6),minor=True); a.grid(which='minor',color='white',lw=.7); a.tick_params(which='minor',length=0)
    A[i,0].set_ylabel(row,fontsize=8,weight='bold')
F.text(.5,-.02,'layers, from first to last fifth of the model',ha='center',fontsize=7.5); cb=F.colorbar(im,ax=A,fraction=.012,pad=.012); cb.set_label('chance of being a hub',fontsize=7); cb.ax.tick_params(labelsize=6.5,length=2); cb.outline.set_visible(False)
F.savefig(D/'hub_depth.pdf',bbox_inches='tight'); F.savefig(D/'hub_depth.png',dpi=150,bbox_inches='tight')

# every layer of every model size, averaged over tasks
models=sorted(L.index,key=lambda m:float(m[7:-1])*(1000 if m.endswith('b') else 1)); gl=w[w.kind.isin(K)].groupby(['metric','kind','task','model','type','layer']).share.sum().reset_index(); gl['p']=gl.share/ph.loc[pd.MultiIndex.from_frame(gl[['metric','task','model','kind']])].to_numpy(); assert gl.p.max()<=1+1e-6
def layers(m,ks,mo):
    out=[]
    for k in ks:
        s_=n_[(n_.metric==m)&(n_.kind==k)&(n_.model==mo)].task.nunique()
        if s_: out.append(gl[(gl.metric==m)&(gl.kind==k)&(gl.model==mo)].groupby(['type','layer']).p.sum().unstack().reindex(index=T_,columns=range(L[mo])).fillna(0).to_numpy()/s_)
    return np.mean(out,0) if out else None
for name,ks in (('start',['Start']),('later',['Slow rise','Plateau'])):
    F=plt.figure(figsize=(7.4,9.3)); gs=F.add_gridspec(12,6,height_ratios=[1]*10+[.12,1],wspace=.07,hspace=.32)
    for i,mo in enumerate([*models,None]):
        for j,(m,n) in enumerate(CE.items()):
            a=F.add_subplot(gs[i+(mo is None),j]); z=layers(m,ks,mo) if mo else np.mean([Z[m,k].to_numpy() for k in ks],0)
            if z is None: a.text(.5,.5,'no such phase' if layers('in_strength',ks,mo) is None else 'no hubs',ha='center',va='center',fontsize=6,transform=a.transAxes); a.set_xticks([]); a.set_yticks([]); print('missing',name,mo,m); continue
            im=a.imshow(z,cmap=CM,vmin=0,vmax=1,aspect='auto',interpolation='nearest'); a.set_yticks(range(7),[TY[t][0] for t in T_] if j==0 else ['']*7,fontsize=5); a.tick_params(length=0,pad=1.5); a.set_xticks([0,z.shape[1]-1],['1',str(z.shape[1])] if mo else ['first','last'],fontsize=5.5); [q.set(color='#cfcabd' if mo else '#6b6459',lw=.6 if mo else .9) for q in a.spines.values()]
            if i==0: a.set_title(n,fontsize=8.5)
            if j==0: a.text(-.78,.5,mo.replace('pythia-','').upper() if mo else 'All\nsizes',transform=a.transAxes,ha='right',va='center',fontsize=8.5,weight=None if mo else 'bold')
    F.text(.5,.075,'layer (last row: fifths of the depth)',ha='center',fontsize=7.5); cb=F.colorbar(im,cax=F.add_axes([.37,.05,.27,.008]),orientation='horizontal'); cb.set_label('chance of being a hub',fontsize=7,labelpad=2); cb.ax.tick_params(labelsize=6,length=2); cb.outline.set_visible(False)
    F.savefig(D/f'hub_layers_{name}.pdf',bbox_inches='tight'); F.savefig(D/f'hub_layers_{name}.png',dpi=130,bbox_inches='tight')
# numbers for the text
for m in ('out_strength','in_strength','betweenness'):
    for ks in (['Start'],['Slow rise','Plateau']): print(m,ks[0],{mo[7:]:[f"{TY[t][0]} {np.round(layers(m,ks,mo)[T_.index(t)][[0,1,2,L[mo]//2,L[mo]-1]],2)}" for t in ('mlp.post','attn.z','attn.v')] for mo in models if layers(m,ks,mo) is not None})
