"""Is persistence only position? Chance that keeps the type and the third of the depth (layers shuffled within thirds), and the hubs that the architecture alone
would give (random networks: same number of edges and strengths on the allowed connections, 10 per checkpoint, 12 checkpoints). Main configuration, elbow. usage: position.py MAIN"""
import sys; MAIN=sys.argv[1]; sys.argv=['run.py',MAIN,'global-mean_0.50','mean/noising/global-valid-position-mean-v1','.50']
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from run import *
from nnets_transformer.phases.chance import allowed
from nnets_transformer.analysis.longitudinal import hub_set
G={'out_strength':'send','closeness_out':'send','in_strength':'receive','closeness_in':'receive','pagerank':'receive','betweenness':'between'}
def near(a):
    k,H,ph,lab=a; rng=np.random.default_rng(0); R=[]
    for m,(x,names,on) in H.items():
        s=[h.site(c) for c in names]; L=max(v[0] for v in s)+1; ty=np.array([f'{t}|{int(3*l/L) if l>=0 else -1}' for l,t in s])
        R+=[dict(r,metric=m,task=k[0],model=k[1]) for r in h.between(x,ty,ph,lab,rng,on) if r['j']==r['i']+1]
    return R
def random_hubs(a):
    """overlap of the real out- and in-strength hubs with those of random networks at the same checkpoint, and with chance that keeps types"""
    e,tr,k,steps,kind,H=a; E_=Repository([E]).select(e,'edges',tr,columns=['step','source','target','strength'],threshold=T); names,src,tgt=allowed(H['in_strength'][1]); at={v:i for i,v in enumerate(names)}; n=len(names); rng=np.random.default_rng(0); R=[]
    pick=[int(v) for q in ('Start','Slow rise','Plateau') for v in np.array(steps)[kind==q][[0,-1]]] if all((kind==q).any() for q in ('Start','Slow rise','Plateau')) else [0,512,20000,100000]
    for st in dict.fromkeys(pick):
        q=E_[(E_.step==st)].drop_duplicates(['source','target']); q=q[1-q.strength<T]; w=q.strength.to_numpy()
        for m in ('out_strength','in_strength'):
            x,nm,_=H[m]; row=x[steps.index(st)]; real={nm[i] for i in np.flatnonzero(row)}; v=[]
            for _ in range(10):
                c=rng.choice(len(src),len(w),replace=False); z=np.bincount((src if m=='out_strength' else tgt)[c],rng.permutation(w),n); z[np.setdiff1d(np.arange(n),np.r_[src[c],tgt[c]])]=np.nan; hs=hub_set(pd.Series(z,index=names),h.ELBOW_QUANTILE,positive=True); v.append(len(hs&real)/max(len(hs|real),1))
            R.append(dict(model=k[1],kind=kind[steps.index(st)],metric=m,random=np.mean(v)))
    return R
if __name__=='__main__':
    S={(s['task'],s['model']):s['frame'] for s in data.load(E)}; P=g.all_phases(O); rep=Repository([E]); J=[]
    for row,tr,_ in rq._each_setting(rep,REP,lambda e,t:0):
        k=row.task,row.model.split('/')[-1]
        if k in S: J.append((row.export_id,tr,*k,S[k].step.tolist()))
    with mp.get_context('spawn').Pool(4) as p: H=dict(p.imap_unordered(read,J,1))
    K={k:g.kinds(S[k].score.to_numpy(),P[k][0]) for k in H}
    def ks(k):
        z=np.array(['']*len(S[k]),object)
        for (u,v),q in zip(P[k][0],K[k]): z[g.own(u,v,len(z)-1)]=q
        return z
    small=[j for j in J if j[2] in ('ioi','sva') and not j[3].endswith(('12b','6.9b'))]
    with mp.get_context('fork').Pool(4) as p: N=p.map(near,[(k,H[k],P[k][0],K[k]) for k in H],1); X=p.map(random_hubs,[(j[0],j[1],(j[2],j[3]),j[4],ks((j[2],j[3])),H[j[2],j[3]]) for j in small],1)
    b=pd.DataFrame([r for q in N for r in q]).dropna(subset=['between','inside','chance']); b['g']=b.metric.map(G); rng=np.random.default_rng(0); f=lambda a:(a.between.mean()-a.chance.mean())/(a.inside.mean()-a.chance.mean())
    for s in (('Start','Fast rise'),('Fast rise','Slow rise'),('Slow rise','Plateau')):
        for q in ('send','between','receive'): z=b[(b.a==s[0])&(b.b==s[1])&(b.g==q)].groupby(['model','task'])[['between','inside','chance']].mean().groupby('model').mean(); v=[f(z.iloc[rng.integers(len(z),size=len(z))]) for _ in range(2000)]; print(s,q,'kept',round(f(z),2),np.quantile(v,[.025,.975]).round(2),'between, inside, chance',z.mean()[['between','inside','chance']].round(2).tolist())
    x=pd.DataFrame([r for q in X for r in q]); print('overlap of real hubs with hubs of random networks\n',x.groupby(['metric','kind']).random.mean().unstack().round(2).to_string())
