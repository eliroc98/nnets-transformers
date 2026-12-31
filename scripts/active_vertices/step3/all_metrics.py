"""Step 3 with every dashboard coefficient except the two densities. usage: all_metrics.py MAIN PART(power|real)
Criteria, fixed before running: a metric counts if its p corrected over all metrics is <= .05 on the 110 solid cuts over all phases, and it keeps
its sign with p <= .05 at 3 or more of the thresholds .7 .8 .85 .95. The whole set counts if own graphs beat the swapped ones (omnibus p <= .05)."""
import sys; PART=sys.argv[2]
import run; from run import *
from itertools import permutations
import multiprocessing as mp
from nnets_transformer.phases.controls import ranks,standard
DROP={'density','admissible_density','in_strength (mean)','out_strength (mean)'}|{f'hub comp: {c}/hook_embed' for c in ('betweenness','closeness_in','closeness_out','in_strength','out_strength','pagerank')}
def frames():
    X={}
    for folder in (f'{M}/artifacts/active-vertices-20261230/inputs/active_positive',):
        for f in glob.glob(f'{folder}/*.pkl'):
            d=pickle.load(open(f,'rb'))
            if d['rep']==data.REPLACEMENT: X[d['task'],d['model'].split('/')[-1]]={h:d['D'][h]['X'] for h in (.7,.8,.85,.9,.95)}
    # same metrics as the dashboard: centralities divided by their value in random graphs (nodes and edges per node differ by a constant within a model)
    C=pd.concat([pd.read_parquet(f'{M}/artifacts/active-vertices-20261230/{f}.parquet') for f in ('graph_chance','graph_chance_other')]); C=C.assign(threshold=C.threshold.round(2)).set_index(['task','model','threshold','step','metric']).chance.unstack()
    for k in X:
        for h in X[k]:
            x=X[k][h].copy(); x['num_edges']=(x['num_edges']/x['active_nodes'].where(x['active_nodes']>0)).fillna(0); c=C.loc[k[0],k[1],h].reindex(x.index).bfill().ffill()
            for n in c: x[n]=(x[n]/c[n].where(c[n]>0)).where(c[n]>0,0.)
            X[k][h]=x
    return X
def tables(X,S,h,names):
    G={}
    for k in S: g=X[k][h].loc[S[k].step.to_numpy()]; G[k]=pd.DataFrame({n:(g[n].bfill().ffill().fillna(0.) if n in g else np.zeros(len(g))) for n in names})
    return G
def full(rows):
    """swap_test plus tests of the whole set: mean squared r, and the number of metrics at p<=.05, against the 120 swaps"""
    own=np.array([r[0] for r in rows]); s=ranks(np.array([r[2] for r in rows])); m=np.stack([r[3] for r in rows]); c=(m*5-m.sum(1,keepdims=True))/4; e=np.arange(len(rows)); R=np.array([s@ranks(c[e,np.array(w)[own]]) for w in permutations(range(5))]); A=np.abs(R)
    p=np.array([(A>=A[i]-1e-12).mean(0) for i in range(120)]); o=(R**2).mean(1); q=(p<=.05).sum(1); top=A.max(1); return dict(r=R[0],p=p[0],p_all=(top[:,None]>=A[0]-1e-12).mean(0),omni=(o>=o[0]-1e-12).mean(),count=int(q[0]),p_count=(q>=q[0]).mean(),expected=float(q.mean()))
def block(n): return 'hub turnover' if 'churn' in n else 'hub composition' if 'comp' in n else 'topology'
def sim(a):
    kind,share,few,seed=a; from power import ar; r=np.random.default_rng(seed); K=64; mods=[]
    for m in B0:
        n=len(m[TASKS[0]]['steps']); g=np.log1p(m[TASKS[0]]['steps']/1000); g=(g-g.mean())/g.std(); o={}
        for t in TASKS: s=standard(m[t]['score'][:,None])[:,0]; o[t]=dict(m[t],metrics=np.column_stack([g+np.sqrt(1-(share if k<few else 0))*ar(r,n)+np.sqrt(share if k<few else 0)*s for k in range(K)]))
        mods.append(o)
    f=full(changes(mods,TASKS)); return kind,share,few,(f['p_all'][:few]<=.05).mean() if few else np.nan,(f['p_all'][few:]<=.05).any(),f['omni']<=.05,f['p_count']<=.05
if PART=='power':
    S,G=load(); B0=build(S,G,True)[0]
if __name__=='__main__' and PART=='power':
    J=[(k,s,f,i) for k,s,f in (('none linked',0,0),('5 of 64 linked',.1,5),('5 of 64 linked',.25,5),('5 of 64 linked',.5,5),('30 of 64 linked',.1,30)) for i in range(40)]
    with mp.get_context('fork').Pool(5) as p: D=pd.DataFrame(p.map(sim,J,4),columns='case share few found any_false omnibus count'.split())
    print(D.groupby(['case','share'],sort=False)[['found','any_false','omnibus','count']].mean().round(2).to_string())
if __name__=='__main__' and PART=='real':
    S,G0=load(); X=frames(); names=[n for n in dict.fromkeys(c for k in X for c in X[k][.9].columns) if n not in DROP]; T9=tables(X,S,.9,names); var=[n for n in names if any(T9[k][n].std()>1e-12 for k in S)]; print(len(names),'metrics; never change:',set(names)-set(var)); names=var; Q=[]; W=[]
    for h in (.9,.7,.8,.85,.95):
        G=tables(X,S,h,names)
        for label,solid in (('solid',True),('all cuts',False)):
            if h!=.9 and not solid: continue
            R=changes(build(S,G,solid)[0],TASKS)
            for when,f in (('all',lambda r:True),('before 8k',lambda r:r[1]<EARLY),('after 8k',lambda r:r[1]>=EARLY)):
                q=[r for r in R if f(r)]; a=full(q); Q+=[dict(threshold=h,cuts=label,phases=when,n=len(q),block=block(n),metric=n,r=a['r'][i],p=a['p'][i],p_all=a['p_all'][i]) for i,n in enumerate(names)]; w=dict(threshold=h,cuts=label,phases=when,n=len(q),omnibus_p=a['omni'],count=a['count'],expected=a['expected'],count_p=a['p_count'])
                for b in ('topology','hub turnover','hub composition'): ix=[i for i,n in enumerate(names) if block(n)==b]; w[b+' p']=full([(o,s,v,m[:,ix]) for o,s,v,m in q])['omni']
                W.append(w)
    Q=pd.DataFrame(Q); W=pd.DataFrame(W); Q.to_csv(O+'step3/all_metrics.csv',index=False); W.to_csv(O+'step3/all_metrics_sets.csv',index=False); pd.set_option('display.width',250,'display.max_columns',30,'display.max_rows',200)
    print(W.round(3).to_string()); main=Q[(Q.threshold==.9)&(Q.cuts=='solid')]; Z=main.pivot(index=['block','metric'],columns='phases',values=['r','p','p_all']); o=Q[(Q.threshold!=.9)&(Q.phases=='all')].merge(main[main.phases=='all'][['metric','r']],on='metric',suffixes=('','_main')); keep=o.assign(ok=(np.sign(o.r)==np.sign(o.r_main))&(o.p<=.05)).groupby('metric').ok.sum(); Z['kept']=[keep[m] for _,m in Z.index]
    for w in ('all','before 8k','after 8k'): d=main[main.phases==w]; print('\n',w,'p<=.05:',(d.p<=.05).sum(),'corrected<=.05:',d[d.p_all<=.05].metric.tolist(),d.groupby('block').p.agg([lambda v:(v<=.05).sum(),'size']).to_dict('index')); print(d.sort_values('p').head(10)[['metric','r','p','p_all']].round(3).to_string(index=False))
    s=main[main.phases=='all'].assign(kept=lambda d:d.metric.map(keep)); print('\npassing both criteria:',s[(s.p_all<=.05)&(s.kept>=3)].metric.tolist()); print('p<=.05 at .9 and kept at 3+:',s[(s.p<=.05)&(s.kept>=3)][['metric','r','p','p_all','kept']].round(3).to_string()); print('|r| max',s.r.abs().max().round(2),'median',s.r.abs().median().round(2))
