"""Metrics by checkpoint over active vertices with the corrected hub rule: a component with centrality 0 is never a hub (hub_set(positive=True)).
Reads inputs/active and replaces only the turnover and composition columns; all other columns are copied. Composition is missing at checkpoints without hubs;
turnover is missing if either checkpoint has none. usage: hub_inputs.py MAIN OUT WORKERS [old: use the old rule and require the columns to equal the saved ones] [only: text in the file name]"""
import sys,os,glob,pickle,time,numpy as np,pandas as pd,multiprocessing as mp
from pathlib import Path
from nnets_transformer.analysis.longitudinal import ELBOW_QUANTILE,ZERO,hub_set,jaccard
from nnets_transformer.analysis.vertices import active,lowest_similarity,restrict
from nnets_transformer.dashboard import rq; from nnets_transformer.dashboard.repository import Repository
M=sys.argv[1]; N=M+'/artifacts/active-vertices-20261230'; E=M+'/exports/full'; OLD='old' in sys.argv[4:]; HUB=('hub churn: ','hub comp: ')
def one(a):
    f,out,e,tr=a; t0=time.time(); d=pickle.load(open(f,'rb')); R=Repository([E],cache_entries=1); low=lowest_similarity(R.select(e,'edges',tr,columns=['step','source','target','similarity'])); inv=R.select(e,'inventory',tr,columns=['component','site']).drop_duplicates('component').set_index('component').site
    T=sorted(d['D']); worst=0.; diff=0; tiny=0
    for i in range(0,len(T),7):
        for t,c in R.select(e,'components',tr,columns=['step','component','metric','value','threshold'],threshold=[float(t) for t in T[i:i+7]]).groupby('threshold'):
            key=next(k for k in T if abs(k-t)<1e-9); X=d['D'][key]['X']; c=restrict(c.reset_index(drop=True),active(c,low)); names,steps,vals=c.component.to_numpy(),c.step.to_numpy(),c.value.to_numpy(float); tiny+=int(((vals>0)&(vals<=ZERO)).sum()); new={}
            for m,at in c.groupby('metric',observed=True).indices.items():
                churn=pd.Series(np.nan,X.index); share={}; prev=None; order=np.argsort(steps[at],kind='stable'); at=at[order]; cut=np.flatnonzero(np.diff(steps[at]))+1
                for q in np.split(at,cut):
                    s=steps[q[0]]; h=hub_set(pd.Series(vals[q],index=names[q]),ELBOW_QUANTILE,positive=not OLD)
                    if prev is not None and (prev|h if OLD else prev and h): churn[s]=1-jaccard(prev,h)
                    prev=h
                    if h: share[s]=inv.reindex(sorted(h)).value_counts()/len(h)
                new[rq.hub_churn_name(m)]=churn
                for k,v in (pd.DataFrame(share).T.sort_index().fillna(0.) if share else pd.DataFrame()).items(): new[rq.hub_comp_name(m,k)]=v.reindex(X.index)
            Y=pd.concat([X[[n for n in X if not n.startswith(HUB)]],pd.DataFrame(new,index=X.index)],axis=1).astype(float)
            if OLD:
                assert set(Y)==set(X),(f,t,set(Y)^set(X)); u,v=Y[list(X)].to_numpy(),X.to_numpy(); assert (np.isnan(u)==np.isnan(v)).all(),(f,t); worst=max(worst,float(np.nanmax(np.abs(u-v))))
            else: d['D'][key]=dict(X=Y)
    if not OLD: o=f'{out}/{Path(f).name}'; d['hubs']='positive'; pickle.dump(d,open(o+'.tmp','wb')); os.replace(o+'.tmp',o)
    return Path(f).name,worst,tiny,round(time.time()-t0)
if __name__=='__main__':
    O=sys.argv[2]; only=[v for v in sys.argv[4:] if v!='old']; os.makedirs(O,exist_ok=True); R=Repository([E]); K={}
    for r in rq.latest_full_exports(R).itertuples():
        for rep,tr in rq._replacements(R,r.export_id).items(): K[r.model.split('/')[-1],r.task,rep]=(r.export_id,tr)
    J=[]
    for f in glob.glob(N+'/inputs/active/*.pkl'):
        if only and only[0] not in f or not OLD and os.path.exists(f'{O}/{Path(f).name}'): continue
        d=pickle.load(open(f,'rb')); J.append((f,O,*K[d['model'].split('/')[-1],d['task'],d['rep']]))
    J.sort(key=lambda j:rq.model_size_key(Path(j[0]).name.split('__')[0]),reverse=True); print(len(J),'files',flush=True); t0=time.time()
    with mp.get_context('spawn').Pool(int(sys.argv[3]),maxtasksperchild=4) as p:
        for i,(n,w,k,s) in enumerate(p.imap_unordered(one,J,1)): print(i+1,round(time.time()-t0),n,f'{s}s','values above 0 but at most 1e-15:',k,*(['largest difference from the saved columns',w] if OLD else []),flush=True)
    print('finished')
