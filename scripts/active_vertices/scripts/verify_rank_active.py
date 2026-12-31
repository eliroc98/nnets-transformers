"""Check of rank_series.py: agreement of some pairs, active vertices with the corrected hub rule, recomputed with scipy.stats.spearmanr measure by measure. usage: verify_rank_active.py MAIN"""
import sys,pickle,glob,warnings,numpy as np,pandas as pd
from scipy.stats import spearmanr
from nnets_transformer.phases import data,graph as g
warnings.filterwarnings('ignore'); M=sys.argv[1]; A=M+'/artifacts/'; N=A+'active-vertices-20261230/networks/'
S=data.load(M+'/exports/full',score=data.SCORE); G,P,D_='mean/noising/global-valid-position-mean-v1','mean/noising/position-aligned-example-mean-v1','donor/noising/resample'
SH={G:'global mean',P:'position mean',D_:'resampled donor'}; F={}
for f in glob.glob(A+'active-vertices-20261230/inputs/active_positive/*.pkl'):
    d=pickle.load(open(f,'rb'))
    if d['rep'] in SH: F[d['rep'],d['task'],d['model'].split('/')[-1]]=d['D']
H={r:pd.read_parquet(N+r.replace('/','_')+'.parquet') for r in SH}
def series(r,t,s):
    D=F[r,s['task'],s['model']]; x=D[min(D,key=lambda k:abs(k-t))]['X'].reindex(s['frame'].step); h=H[r]; h=h[(h.task==s['task'])&(h.model==s['model'])&np.isclose(h.threshold,t)].set_index(['step','metric']).chance.unstack().reindex(x.index)
    return g.size_free(x.bfill().ffill().fillna(0.),s['frame'].num_nodes.iloc[0],h.bfill().ffill(),'active')
U=pd.read_csv(N+'rank_series_pairs.csv').set_index(['a','b','category']).agreement
for a,b in (((G,.5),(G,.55)),((G,.65),(P,.95)),((G,.6),(D_,.9))):
    R={c:[] for c in ('Topology','Hub turnover','Hub composition')}
    for s in S:
        x,y=series(*a,s),series(*b,s); q={c:[] for c in R}
        for n in set(x)|set(y):
            raw=n.replace(' / chance','')
            if g.left_out(raw,'active'): continue
            u=x[n].round(12) if n in x else x.iloc[:,0]*0; v=y[n].round(12) if n in y else y.iloc[:,0]*0
            if u.nunique()>1 and v.nunique()>1: q[g.block(n)].append(spearmanr(u,v)[0])
        for c in R: R[c].append(np.mean(q[c]))
    na,nb=sorted((f'{SH[k]} {t}' for k,t in (a,b)))
    for c in R: print(na,'|',nb,'|',c,round(np.mean(R[c]),6),'saved',round(U[na,nb,c],6))
