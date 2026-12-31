"""Metrics by checkpoint of every setting, replacement and threshold, over all or over active vertices: same files as phases-20261228/inputs
(extract_all.py of elastic-net-20261228), but means, medians and hub sets are computed again from components.parquet with the package's own functions.
12B has no excluded checkpoints here, and turnover is taken across the gaps. Also saves which components are active.
usage: inputs.py MAIN OUT WORKERS all|active|both [only: text in 'model__task__replacement'] ; finished files are kept"""
import sys,os,pickle,time,hashlib,numpy as np,pandas as pd
import multiprocessing as mp
from nnets_transformer.analysis.features import metric_features,composition_features
from nnets_transformer.analysis.longitudinal import ELBOW_QUANTILE
from nnets_transformer.analysis.vertices import active,lowest_similarity,restrict
from nnets_transformer.dashboard import rq
from nnets_transformer.dashboard.repository import Repository
CHECK=(.85,.9,.95)  # thresholds of the usable configurations; over all vertices only these are recomputed, to compare with the saved files
COLS=['trajectory_id','threshold','resolution','graph_version','metric','step','component','value']
def one(a):
    exports,out,eid,tid,task,model,rep,how=a; t0=time.time(); R=Repository([exports],cache_entries=1); name=f'{model}__{task}__{hashlib.md5(rep.encode()).hexdigest()[:8]}.pkl'
    low=lowest_similarity(R.select(eid,'edges',tid,columns=['step','source','target','similarity'])); tf=R.select(eid,'trajectory_features',tid).sort_values('step'); inv=R.select(eid,'inventory',tid,columns=['component','site']).drop_duplicates('component')
    D={h:{} for h in how}; worst=0; share=[]
    G=list(tf.groupby('threshold')); part={}
    for i,(t,rows) in enumerate(G):
        if i%7==0: part=None; part={u:q for u,q in R.select(eid,'components',tid,columns=COLS,threshold=[float(u) for u,_ in G[i:i+7]]).groupby('threshold')}  # a third of the table at a time: memory
        c=part.pop(t).reset_index(drop=True); c['trajectory_id']=tid; on=active(c,low); one_=c.metric.to_numpy()==c.metric.iloc[0]; k=pd.Series(on[one_]).groupby(c.step.to_numpy()[one_]).sum(); worst=max(worst,int((k.reindex(rows.step).to_numpy()-rows.active_nodes.to_numpy()).__abs__().max()))
        for h in how:
            if h=='all' and round(t,2) not in CHECK: continue
            x=restrict(c,on) if h=='active' else c; mf=metric_features(x,(ELBOW_QUANTILE,)); steps,cols=rq.topology_columns(rows,mf); X=pd.DataFrame({n:v for n,v in cols.items() if n in rq.GRAPH_FEATURES or not np.isnan(v).all()},index=steps)
            for m,g in mf.groupby('metric'): X[rq.hub_churn_name(m)]=g.set_index('step').churn.astype(float).reindex(X.index)
            comp=composition_features(x,inv,(ELBOW_QUANTILE,))
            for n,s in rq._composition_series(comp).items(): X[n]=s.reindex(X.index)
            D[h][float(t)]=dict(X=X.astype(float))
    for h in how: f=f'{out}/{h}/{name}'; pickle.dump(dict(task=task,model=model,rep=rep,vertices=h,D=D[h]),open(f+'.tmp','wb')); os.replace(f+'.tmp',f)
    return name,worst,round(time.time()-t0)
if __name__=='__main__':
    M,O,W,how=sys.argv[1:5]; only=sys.argv[5] if sys.argv[5:] else ''; how=['all','active'] if how=='both' else [how]; [os.makedirs(f'{O}/{h}',exist_ok=True) for h in how]; E=M+'/exports/full'; R=Repository([E]); J=[]
    for r in rq.latest_full_exports(R).itertuples():
        m=r.model.split('/')[-1]
        for rep,tid in rq._replacements(R,r.export_id).items():
            if rep.startswith('zero') or 'matched' in rep or only not in f'{m}__{r.task}__{rep}': continue
            f=f'{m}__{r.task}__{hashlib.md5(rep.encode()).hexdigest()[:8]}.pkl'
            if not all(os.path.exists(f'{O}/{h}/{f}') for h in how): J.append((E,O,r.export_id,tid,r.task,m,rep,how))
    J.sort(key=lambda j:rq.model_size_key(j[5]),reverse=True); t0=time.time(); print(len(J),'to do',flush=True); bad=0
    with mp.get_context('spawn').Pool(int(W),maxtasksperchild=4) as p:  # ProcessPoolExecutor with max_tasks_per_child hung after 4 tasks per worker
        for i,(n,w,s) in enumerate(p.imap_unordered(one,J,1)): bad+=w>0; print(i+1,round(time.time()-t0),n,'largest difference from the saved number of active components',w,f'{s}s',flush=True)
    print('finished; files where the number of active components differs:',bad)
