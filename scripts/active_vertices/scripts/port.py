"""Copies the scripts of phases-first-20261229 into this folder (over active vertices) and into check_all/ (over all vertices, must give the saved results).
Only the replacements below are made; every one must match the stated number of times. Diffs go to diffs/. usage: port.py MAIN"""
import sys,difflib,shutil; from pathlib import Path
M=Path(sys.argv[1]); OLD=M/'artifacts/phases-first-20261229'; NEW=M/'artifacts/active-vertices-20261230'; LOG=NEW/'logs'; SRC="'phases-first-20261229'"
Z4="('zero_0.85','global-mean_0.85','position-mean_0.95','resampled-donor_0.95')"; Z3="('global-mean_0.85','position-mean_0.95','resampled-donor_0.95')"
NAMES={'queries':'Q','keys':'K','values':'V','rotary queries':'Q (rot)','rotary keys':'K (rot)','head outputs':'O','MLPs':'MLP','embedding':'Emb'}
def edits(root,v):
    art=f"artifacts/{root.relative_to(M/'artifacts')}"; act=v=='active'; inputs=f'{NEW}/inputs/'+('active_positive' if act else 'all')  # active_positive: a component with centrality 0 is never a hub (hub_inputs.py)
    files=[("for folder,clean in (('phases-20261228',False),('pythia-12b-clean-20261229',True)):\n        for f in glob.glob(f'{M}/artifacts/{folder}/inputs/*.pkl'):\n            if ('pythia-12b' in Path(f).name)==clean:",f"for folder in ('{inputs}',):\n        for f in glob.glob(f'{{folder}}/*.pkl'):\n            if True:",1)]
    want=[("for folder,want in (('phases-20261228',False),('pythia-12b-clean-20261229',True)):\n        for f in glob.glob(f'{M}/artifacts/{folder}/inputs/*.pkl'):\n            if ('pythia-12b' in f)!=want: continue",f"for folder in ('{inputs}',):\n        for f in glob.glob(f'{{folder}}/*.pkl'):",1)]
    E={
    'networks/radar.py':files+[("v=g.size_free(x,nodes,h.reindex(x.index).bfill().ffill())",f"v=g.size_free(x,nodes,h.reindex(x.index).bfill().ffill(),'{v}')",1),
        ("edges=float((e/nodes).median())","edges=float((e/x['active_nodes'].where(x['active_nodes']>0)).fillna(0).median())" if act else "edges=float((e/nodes).median())",1)],
    'networks/choose.py':[],
    'configurations/compare.py':[("ORDER=['zero_0.85','global-mean_0.85'","ORDER=['global-mean_0.85'",1),("|{'old':O}","",1),("print('common in all four',(T['common in']==4)","print('common in all three',(T['common in']==3)",1)],
    'configurations/lead.py':[(Z4,Z3,1)],'configurations/lead_ar1.py':[],
    'configurations/same_threshold.py':[("C=dict(zero=('zero_noising','zero/noising'),global_mean=","C=dict(global_mean=",1),("'--threshold','.95','--log-root',str(M/'logs')]",f"'--threshold','.95','--vertices','{v}','--inputs','{inputs}','--log-root','{LOG}']",1),("dict(zero=W/'zero',global_mean=","dict(global_mean=",1)]
        +([] if act else [("O/'networks'/f'{f}.parquet'",f"Path('{OLD}')/'networks'/f'{{f}}.parquet'",1)]),
    'paper_figures/rq3.py':[(f"'{a}'" if a!='embedding' else "'embed':'embedding'",f"'{b}'" if a!='embedding' else "'embed':'Emb'",1) for a,b in NAMES.items()],
    'paper_figures/rq3_numbers.py':[],'paper_figures/paths.py':[],'paper_figures/hub_matrices.py':[],
    'paper_figures/network_example.py':[(Z4,Z3,1)],
    'paper_figures/hub_types.py':[(f"('{a}',",f"('{b}',",1) for a,b in (('Embedding','Emb'),('Feed-forward','MLP'),('Values','V'),('Head outputs','O'),('Queries','Q'),('Rotary queries','Q (rot)'),('Keys','K'),('Rotary keys','K (rot)'))],
    'replacement_check/step1.py':[("C={'zero .85':W/'zero_0.85','global mean .85'","C={'global mean .85'",1),("'zero .95':W/'same_threshold/zero',","",1)],
    'replacement_check/permutation.py':[("C={'zero .85':W/'zero_0.85','global mean .85'","C={'global mean .85'",1),("'zero .95':W/'same_threshold/zero',","",1)],
    'step3/run.py':want+[("O=M+'/artifacts/phases-first-20261229/'",f"O=M+'/{art}/'",1)],
    'step3/all_metrics.py':want+[("f'{M}/artifacts/phases-first-20261229/{f}.parquet'",f"f'{{M}}/{art}/{{f}}.parquet'",1)]
        +([("x=X[k][h].copy(); c=","x=X[k][h].copy(); x['num_edges']=(x['num_edges']/x['active_nodes'].where(x['active_nodes']>0)).fillna(0); c=",1)] if act else []),
    'hubs/run.py':[("O=Path(M)/'artifacts/phases-first-20261229'",f"O=Path(M)/'{art}'",1)],
    'hubs/matrices.py':[],'hubs/summary.py':[],
    'hubs/table.py':[("('global-mean_0.85','zero_0.85','position-mean_0.95','resampled-donor_0.95')",Z3,1)],
    'hubs/position.py':[],'hubs/component_types.py':[],
    }
    if not act: # inputs/all holds three thresholds only, so this control reads the saved inputs and random networks; the option then has to change nothing
        E['networks/radar.py']=[("if ('pythia-12b' in Path(f).name)==clean: d=pickle.load(open(f,'rb')); out.setdefault","if ('pythia-12b' in Path(f).name)==clean and (d:=pickle.load(open(f,'rb')))['rep'] in ('mean/noising/global-valid-position-mean-v1','mean/noising/position-aligned-example-mean-v1','donor/noising/resample'): out.setdefault",1),
            ("pd.read_parquet(H/(rep",f"pd.read_parquet(Path('{OLD}/networks')/(rep",1),("h.reindex(x.index).bfill().ffill())","h.reindex(x.index).bfill().ffill(),'all')",1)]
    # rule for retaining a configuration, changed by the user on 30 December 2026: no empty network and threshold below 1. networks/: new rule; networks_old_rule/: old rule
    par=[("pd.read_parquet(H/(rep","pd.read_parquet(H.parent/'networks'/(rep",1)] if act else []
    E['networks_old_rule/radar.py']=E['networks/radar.py']+par; E['networks_old_rule/choose.py']=[]
    E['networks/radar.py']=E['networks/radar.py']+[("ok=((x['active_nodes'].fillna(0)>=nodes/2)&(x['admissible_density'].fillna(0)<.9)).to_numpy()","ok=(e>0).to_numpy()",1),("if ok.mean()>=.9:","if ok.all() and t<1:",1)]
    E['networks/choose.py']=[("R['ok']=R.worst>=.9;","R['ok']=(R.worst==1)&(R.index.get_level_values('threshold')<1);",1),("ax=['usable',*(f'near {b}'","ax=[*(f'near {b}'",1),(".sort_values('overall',ascending=False).head(8)",".sort_values('overall',ascending=False)",1)]
    # hubs: keep which components are vertices at each checkpoint; chance moves hubs only among those
    E['hubs/run.py']+=[("from nnets_transformer.phases import data,graph as g,hubs as h","from nnets_transformer.phases import data,graph as g,hubs as h; from nnets_transformer.analysis.vertices import active,lowest_similarity,restrict",1),
        ("columns=['step','component','metric','value'],threshold=T); return","columns=['step','component','metric','value','threshold'],threshold=T).drop_duplicates(['step','component','metric']); "+("c=restrict(c,active(c,lowest_similarity(Repository([E]).select(e,'edges',tr,columns=['step','source','target','similarity'])))); " if act else "")+"return",1),
        ("(task,model),{m:h.members(q.drop_duplicates(['step','component']),steps,*([.95] if Q95 else [])) for m,q","(task,model),{m:(*h.members(q.drop_duplicates(['step','component']),steps,*([.95] if Q95 else [])),h.present(q,steps)) for m,q",1),
        ("for m,(x,names) in H.items():","for m,(x,names,on) in H.items():",1),("h.between(x,ty,p,l,rng)","h.between(x,ty,p,l,rng,on)",1),("h.final(x,ty)","h.final(x,ty,on)",1),
        ("w=x[g.own(u,v,len(x)-1)].mean(0)\n","w=x[g.own(u,v,len(x)-1)].mean(0); here=on[g.own(u,v,len(x)-1)].mean(0)\n",1),("share=w[i],component=names[i]) for i in np.flatnonzero(w>0)]","share=w[i],active=here[i],component=names[i]) for i in np.flatnonzero(here>0)]",1),
        ("(a_,n1),(b_,n2)=x[m],y[m];","(a_,n1,_),(b_,n2,on)=x[m],y[m];",1),("b_[:,h.shuffled(ty,rng)]","h.moved(b_,ty,rng,on)",1)]
    E['hubs/matrices.py']+=[("for m,(x,_) in H[k].items()","for m,(x,_,_) in H[k].items()",1)]
    E['hubs/position.py']+=[("for m,(x,names) in H.items():","for m,(x,names,on) in H.items():",1),("h.between(x,ty,ph,lab,rng)","h.between(x,ty,ph,lab,rng,on)",1),("x,nm=H[m]; row","x,nm,_=H[m]; row",1)]
    if act: E['hubs/position.py']+=[("z=np.bincount((src if m=='out_strength' else tgt)[c],rng.permutation(w),n);","z=np.bincount((src if m=='out_strength' else tgt)[c],rng.permutation(w),n); z[np.setdiff1d(np.arange(n),np.r_[src[c],tgt[c]])]=np.nan;",1)]
    # `where` now also lists components that were never a hub, with their share of active checkpoints
    E['hubs/summary.py']+=[]; E['paper_figures/hub_types.py']+=[("w=w[w.type!='embed'];","w=w[(w.type!='embed')&(w['share']>0)];",1)]
    if act: # corrected hub rule: a component with centrality 0 is never a hub; betweenness hubs are described only over networks that have any (betweenness_hubs.py)
        E['hubs/run.py']+=[("steps,*([.95] if Q95 else [])),h.present(q,steps))","steps,*([.95] if Q95 else [h.ELBOW_QUANTILE]),positive=True),h.present(q,steps))",1),
            ("        for (u,v),q in zip(ph,lab):\n            w=x[g.own(u,v,len(x)-1)].mean(0); here=on[g.own(u,v,len(x)-1)].mean(0)\n","        for i_,((u,v),q) in enumerate(zip(ph,lab)):\n            z=x[g.own(u,v,len(x)-1)]; some=z.any(1)\n            if not some.any(): continue  # no hubs in this phase\n            w=z[some].mean(0); here=on[g.own(u,v,len(x)-1)][some].mean(0)\n",1),
            ("D+=[dict(metric=m,kind=q,","D+=[dict(metric=m,kind=q,phase=i_,",1)]
        E['hubs/position.py']+=[("hub_set(pd.Series(z,index=names),h.ELBOW_QUANTILE)","hub_set(pd.Series(z,index=names),h.ELBOW_QUANTILE,positive=True)",1)]
        join=".reset_index(drop=True).join(pd.read_parquet(f/'betweenness_hubs.parquet')); c="
        for s in ('hubs/component_types.py','paper_figures/hub_types.py'): E[s]+=[("x=pd.read_parquet(f/'graph_series.parquet').reset_index(drop=True); c=","x=pd.read_parquet(f/'graph_series.parquet')"+join,1)]
        # phases are averaged only if they have hubs
        E['paper_figures/hub_types.py']+=[("a.text(.5,.5,'no such phase'","a.text(.5,.5,'no such phase' if layers('in_strength',ks,mo) is None else 'no hubs'",1)]
        E['paper_figures/hub_types.py']+=[("w=pd.read_parquet(O/f'hubs/{N}_elbow_where.parquet'); w=w","w=pd.read_parquet(O/f'hubs/{N}_elbow_where.parquet'); ph=w.groupby(['metric','task','model','kind']).phase.nunique(); w=w",1),
            ("ph=pd.read_parquet(f/'graph_phases.parquet',columns=['task','model','phase','kind']).drop_duplicates().groupby(['task','model','kind']).size()\n","",1),
            ("n_=pd.read_parquet(O/f'hubs/{N}_elbow_final.parquet')[['task'","n_=pd.read_parquet(O/f'hubs/{N}_elbow_final.parquet').query('hubs>0')[['task'",1),
            ("ph.loc[pd.MultiIndex.from_frame(g[['task','model','kind']])]","ph.loc[pd.MultiIndex.from_frame(g[['metric','task','model','kind']])]",1),("ph.loc[pd.MultiIndex.from_frame(gl[['task','model','kind']])]","ph.loc[pd.MultiIndex.from_frame(gl[['metric','task','model','kind']])]",1)]
        E['hubs/summary.py']+=[("F[F.kind!=''].assign(none=F.hubs==0)","rd('final').query("+'"kind!=\'\'"'+").assign(none=lambda d:d.hubs==0)",1)]
        E['networks/radar.py']+=[('n not in g.LEFT_OUT',"not g.left_out(n,'active')",1)]
        E['step3/run.py']+=[("CENT=['betweenness',","CENT=[",1)]  # turnover without betweenness hubs
    if act: # main configuration: the first of the ranking with the corrected hub rule (user, 31 December 2026), global mean .50; checks: position mean .95 and resampled donor .90. The control over all vertices keeps the configurations of the saved results
        G,R=("global-mean_0.85","global-mean_0.50"),("resampled-donor_0.95","resampled-donor_0.90")
        for f,n,k in (('configurations/compare.py',1,1),('configurations/lead.py',1,1),('paper_figures/rq3.py',1,1),('paper_figures/rq3_numbers.py',1,1),('paper_figures/paths.py',1,0),('paper_figures/hub_matrices.py',1,0),('paper_figures/network_example.py',2,1),('paper_figures/hub_types.py',1,0),
            ('hubs/table.py',2,1),('hubs/position.py',1,0),('hubs/component_types.py',1,1),('replacement_check/step1.py',1,0),('replacement_check/permutation.py',1,0)): E[f]=E[f]+[(*G,n)]*(n>0)+[(*R,k)]*(k>0)
        # at .65 rotary queries are never out-strength or out-closeness hubs, so graph.py has no column for them; as in graph.load, a type that is never a hub counts as 0
        E['paper_figures/hub_types.py']+=[("q=x[[f'hub comp: {m}/{t}' for t in TY if t!='embed']].set_axis(","q=x.reindex(columns=[f'hub comp: {m}/{t}' for t in TY if t!='embed'],fill_value=0.).set_axis(",1)]
        E['hubs/component_types.py']+=[("q=x[[f'hub comp: {m}/{t}' for t in TY]].set_axis(","q=x.reindex(columns=[f'hub comp: {m}/{t}' for t in TY],fill_value=0.).set_axis(",1)]
        E['paper_figures/rq3.py']+=[('a.set_xlim(0,1.45)','a.set_xlim(0,1.65)',1)]  # distances for topology now reach 1.58
        E['paper_figures/rq3.py']+=[("t+(', 0.85' if '0.85' in n else ', 0.95')","t+', '+n.split('_')[1]",1)]
        E['paper_figures/network_example.py']+=[("global mean .85 over training","global mean .50 over training",1)]
        E['paper_figures/network_example.py']+=[(" a.axhline(.5,color='#9a9daa',lw=.6,ls=':');","",1)]  # the midpoint leaves the paper (user, 31 December 2026)
        E['hubs/position.py']+=[("'mean/noising/global-valid-position-mean-v1','.85']","'mean/noising/global-valid-position-mean-v1','.50']",1)]
        for f in ('replacement_check/step1.py','replacement_check/permutation.py'): E[f]+=[("'global mean .85'","'global mean .50'",1),("'resampled .95':W/'resampled-donor_0.95'","'resampled .90':W/'resampled-donor_0.90','resampled .95':W/'resampled-donor_0.95'",1)]
    return E
for root,v in ((NEW,'active'),(NEW/'check_all','all')):
    for f,q in edits(root,v).items():
        a=(OLD/f.replace('networks_old_rule','networks')).read_text(); b=a
        for x,y,n in q:
            if b.count(x)!=n: sys.exit(f'{f}: found {b.count(x)} times, expected {n}: {x}')
            b=b.replace(x,y)
        (root/f).parent.mkdir(parents=True,exist_ok=True); ((root/f).write_text(b) if not (root/f).exists() or (root/f).read_text()!=b else None); d=NEW/'diffs'/v/(f.replace('/','__')+'.diff'); d.parent.mkdir(parents=True,exist_ok=True); d.write_text(''.join(difflib.unified_diff(a.splitlines(1),b.splitlines(1),f'phases-first-20261229/{f}',str((root/f).relative_to(M/'artifacts'))))or 'identical copy\n')
    for f in ('cuts.json','settings.csv','robustness/cuts.csv','networks/cuts_task_score.json','networks_old_rule/cuts_task_score.json','replacement_check/prompts.csv'): (root/f).parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(OLD/f.replace('networks_old_rule','networks'),root/f)
# Figure 1 of the paper also shows measured hubs
a=(M.parents[1]/'paper/figures/intro_lens.py').read_text(); b=a
for x,y in (('["step", "component", "metric", "value"], threshold=.85)','["step", "component", "metric", "value", "threshold"], threshold=.85)\n    components = restrict(components, active(components, lowest_similarity(repository.select(\n        export, "edges", trajectory, ["step", "source", "target", "similarity"]))))'),
    ('from nnets_transformer.dashboard import rq\n','from nnets_transformer.analysis.vertices import active, lowest_similarity, restrict\nfrom nnets_transformer.dashboard import rq\n')):
    assert b.count(x)==1,x; b=b.replace(x,y)
for x,y,n in (('threshold=.85)','threshold=.50)',2),('global-mean_0.85','global-mean_0.50',1)): assert b.count(x)==n,x; b=b.replace(x,y)
x='members(components[components.metric == metric], steps)'; assert b.count(x)==1; b=b.replace(x,x[:-1]+', positive=True)')  # corrected hub rule
(NEW/'paper_figures/intro_lens.py').write_text(b); (NEW/'diffs/active/paper_figures__intro_lens.py.diff').write_text(''.join(difflib.unified_diff(a.splitlines(1),b.splitlines(1),'paper/figures/intro_lens.py','paper_figures/intro_lens.py')))
pass; (NEW/'networks/draw.py').unlink(missing_ok=True); (NEW/'check_all/networks/draw.py').unlink(missing_ok=True)  # the paper's version, without matched donors
print('ported')
