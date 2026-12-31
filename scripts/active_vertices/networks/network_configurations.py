"""Radar of the best retained threshold of each replacement (agreements of rank_series.py, before rescaling), and share of non-empty networks by threshold. usage: network_configurations.py NETWORKS_FOLDER OUT_PREFIX"""
import sys,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
H=Path(sys.argv[1]); R=pd.read_csv(H/'radar_nozero.csv'); R=R[R.threshold<1]; Q=pd.read_csv(H/'rank_series.csv'); BEST=Q.loc[Q.groupby('rep')['scaled overall'].idxmax()].set_index('rep').threshold.to_dict(); B=['Topology','Hub turnover','Hub composition']; ax=[*(f'near {b}' for b in B),*(f'others {b}' for b in B)]
lab=['Nearby thresholds:\ntopology','Nearby thresholds:\nhub turnover','Nearby thresholds:\nhub composition','Other replacements:\ntopology','Other replacements:\nhub turnover','Other replacements:\nhub composition']
ink,mu,gr='#201c17','#6b6459','#ddd7ca'; col={'zero':'#2a6fbb','global mean':'#d1661f','position mean':'#2f8f5b','resampled donor':'#9a4fb0'}; mk={'zero':'o','global mean':'s','position mean':'^','resampled donor':'D'}
plt.rcParams.update({'font.family':'sans-serif','font.size':9,'text.color':ink,'axes.labelcolor':ink,'xtick.color':mu,'ytick.color':mu})
f=plt.figure(figsize=(11.5,5)); a=f.add_axes([.07,.17,.36,.62],projection='polar'); th=np.linspace(0,2*np.pi,len(ax),endpoint=False); a.set_theta_offset(np.pi/2); a.set_theta_direction(-1)
for rep,t in ((r,BEST[r]) for r in ('global mean','position mean','resampled donor')):
    v=Q[(Q.rep==rep)&np.isclose(Q.threshold,t)][ax].iloc[0].to_numpy(float); a.plot(np.r_[th,th[0]],np.r_[v,v[0]],color=col[rep],lw=2,marker=mk[rep],ms=5.5,label=f'{rep.capitalize()}, {t:.2f}')
a.set_xticks(th,lab,fontsize=8); a.tick_params(axis='x',pad=14); a.set_ylim(0,.75); a.set_yticks([.2,.4,.6],['.2','.4','.6'],fontsize=7); a.grid(color=gr); a.spines['polar'].set_color(gr); a.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,frameon=False)
f.text(.02,.94,'(a) Agreement of the best threshold of each replacement',fontsize=11,weight='bold'); f.text(.02,.9,'Outward is better. Agreement is the mean rank correlation of the measures over checkpoints.',color=mu,fontsize=8.5)
b=f.add_axes([.56,.17,.29,.62]); f.text(.52,.94,'(b) Non-empty networks in the lowest task',fontsize=11,weight='bold'); f.text(.52,.9,'Configurations on the dashed line, without any empty network, are retained.',color=mu,fontsize=8.5)
for rep,q in R.groupby('rep'):
    q=q.sort_values('threshold')
    if rep.startswith('matched'): continue
    b.plot(q.threshold,q.worst,color=col[rep],lw=2,marker=mk.get(rep,'x'),ms=4)
for y,n,rep in ((1.0,'Global mean','global mean'),(.9,'Position mean','position mean'),(.8,'Resampled donor','resampled donor')): b.text(1.03,y,n,color=ink,va='center',fontsize=8.5,transform=b.get_yaxis_transform())
for y,rep in ((1.0,'global mean'),(.9,'position mean'),(.8,'resampled donor')): b.plot([1.015],[y],marker=mk[rep],color=col[rep],ms=5,transform=b.get_yaxis_transform(),clip_on=False)
b.axhline(1,color=mu,lw=1,ls='--'); b.set_ylim(-.03,1.04); b.set_xlabel('Edge threshold'); b.set_ylabel('Share of non-empty networks'); b.grid(color=gr,lw=.6); [b.spines[k].set_visible(False) for k in ('top','right')]
f.savefig(sys.argv[2]+'.png',dpi=130); f.savefig(sys.argv[2]+'.pdf')
