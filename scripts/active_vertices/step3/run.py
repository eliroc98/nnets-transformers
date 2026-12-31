"""Step 3, main test: seven graph metrics against the learning of their own task. usage: run.py MAIN"""
import glob,json,pickle,sys
import numpy as np,pandas as pd
from nnets_transformer.phases import data
from nnets_transformer.phases.controls import EARLY,changes,swap_test
from nnets_transformer.phases.rule import stretches
M=sys.argv[1]; O=M+'/artifacts/active-vertices-20261230/'; TASKS=['induction','gendered_pronoun','sva','greater_than','ioi']
CENT=['closeness_in','closeness_out','in_strength','out_strength','pagerank']
def seven(X):
    churn=X[[f'hub churn: {c}' for c in CENT if f'hub churn: {c}' in X]].mean(axis=1)
    return pd.DataFrame({'active nodes':X['active_nodes'],'number of edges':X['num_edges'],'mean betweenness':X['betweenness (mean)'],'PageRank unevenness':X['pagerank (mean)']-X['pagerank (median)'],
        'median in-strength':X['in_strength (median)'],'closeness-in unevenness':X['closeness_in (mean)']-X['closeness_in (median)'],'hub turnover':churn})
def load():
    G={}
    for folder in (f'{M}/artifacts/active-vertices-20261230/inputs/active_positive',):
        for f in glob.glob(f'{folder}/*.pkl'):
            d=pickle.load(open(f,'rb'))
            if d['rep']==data.REPLACEMENT: G[d['task'],d['model'].split('/')[-1]]=seven(d['D'][data.THRESHOLD]['X'])
    S={(s['task'],s['model']):s['frame'] for s in data.load(M+'/exports/full')}; G2={(s['task'],s['model']):s['frame'].set_index('step').score for s in data.load(M+'/exports/full',score='margin')}
    for k in S:
        g=G[k]; st=S[k].step.to_numpy(); assert set(st)<=set(g.index),k; g=g.loc[st]; assert np.allclose(g['number of edges'],S[k].num_edges),k; miss=g.isna().sum(); miss=miss[miss>0]
        if len(miss) and (list(miss.index)!=['hub turnover'] or miss.iloc[0]>2): print('missing',k,miss.to_dict())
        G[k]=g.bfill().ffill().fillna(0.); G[k]['(check) margin score']=G2[k].loc[st].to_numpy()
    return S,G
def build(S,G,solid):
    good=pd.read_csv(O+'robustness/cuts.csv'); good=good[good.solid] if solid else good; keep=set(zip(good.task,good.model,good['at'])); C={(c['task'],c['model']):c for c in json.load(open(O+'cuts.json'))}; out=[]
    for m in dict.fromkeys(k[1] for k in S): out.append({t:dict(steps=S[t,m].step.to_numpy(),score=S[t,m].score.to_numpy(),metrics=G[t,m].to_numpy(float),stretches=stretches([c for c in C[t,m]['transitions'] if (t,m,c['at']) in keep],len(S[t,m]))) for t in TASKS})
    return out,list(dict.fromkeys(k[1] for k in S))
if __name__=='__main__':
    S,G=load(); names=list(G[TASKS[0],'pythia-1b'].columns); k=7; T=[]; L=[]
    for label,solid in (('solid cuts',True),('all cuts',False)):
        B,models=build(S,G,solid); parts=[changes([b],TASKS) for b in B]; R=[r for p in parts for r in p]; print(label,len(R),'phases')
        for when,f in (('all',lambda r:True),('before 8k',lambda r:r[1]<EARLY),('after 8k',lambda r:r[1]>=EARLY)):
            q=[r for r in R if f(r)]; a=swap_test([(o,s,v,m[:,:k]) for o,s,v,m in q],5); c=swap_test([(o,s,v,m[:,k:]) for o,s,v,m in q],5)
            T+=[dict(cuts=label,phases=when,n=len(q),metric=names[i],r=a['r'][i],p=a['p'][i],p_all=a['p_all'][i]) for i in range(k)]+[dict(cuts=label,phases=when,n=len(q),metric=names[k],r=c['r'][0],p=c['p'][0],p_all=np.nan)]
        if solid:
            for i,m in enumerate(models): w=swap_test([r for j,p in enumerate(parts) for r in p if j!=i],5); L+=[dict(left_out=m,metric=n,r=x,p=y) for n,x,y in zip(names,w['r'],w['p'])]
            each=pd.DataFrame({m:swap_test(p,5)['r'] for m,p in zip(models,parts)},index=names); bt=pd.DataFrame({t:[np.corrcoef(pd.Series([r[2] for r in R if r[0]==i]).rank(),pd.Series([r[3][i,j]-np.delete(r[3][:,j],i).mean() for r in R if r[0]==i]).rank())[0,1] for j in range(len(names))] for i,t in enumerate(TASKS)},index=names)
    T=pd.DataFrame(T); T.to_csv(O+'step3/test.csv',index=False); L=pd.DataFrame(L); L.to_csv(O+'step3/leave_one_model_out.csv',index=False); each.to_csv(O+'step3/by_model.csv'); bt.to_csv(O+'step3/by_task.csv'); pd.set_option('display.width',220,'display.max_columns',30)
    print(T.pivot(index='metric',columns=['cuts','phases'],values='r').loc[names].round(2).to_string()); print(T.pivot(index='metric',columns=['cuts','phases'],values='p').loc[names].round(3).to_string()); print('corrected'); print(T.pivot(index='metric',columns=['cuts','phases'],values='p_all').loc[names].round(3).to_string())
    print(L.groupby('metric').agg(r_min=('r','min'),r_max=('r','max'),p_min=('p','min'),p_max=('p','max')).loc[names].round(3)); print('by model'); print(each.round(2).to_string()); print('same sign as overall',(np.sign(each).T==np.sign(T[(T.cuts=='solid cuts')&(T.phases=='all')].set_index('metric').r.loc[names])).sum().to_dict()); print('by task'); print(bt.round(2).to_string())
