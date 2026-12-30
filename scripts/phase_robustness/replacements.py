"""P(correct) under the other replacement methods: same values? same cuts? usage: replacements.py MAIN x"""
import sys; sys.argv=[sys.argv[0],sys.argv[1],'none']
import multiprocessing as mp,glob,pickle; from check import *
def one(rep):
    B={(s['task'],s['model']):s['frame'] for s in data.load(M+'/exports/full')}; Q=[]; d=[]
    for s in data.load(M+'/exports/full',replacement=rep):
        k=(s['task'],s['model']); b,f=B[k],s['frame']; j=b.merge(f,on='step'); g=(j.score_x-j.score_y).abs(); d.append((k,len(b)-len(f),g.max(),g.median(),np.corrcoef(j.score_x,j.score_y)[0,1])); st=b.step.to_numpy(); Q.append(rows(k,rep,[int(np.searchsorted(st,f.step.iloc[i])) for i in find_bends(f.score.to_numpy())],st)[0])
    h=pd.DataFrame([x for q in Q for x in q]); D=pd.DataFrame(d,columns='k missing max median r'.split()); return rep,len(D),(D['max']<1e-6).sum(),D['max'].max(),D['median'].max(),D.r.min(),(D.missing!=0).sum(),h.found.mean(),D.sort_values('max').k.iloc[-3:].tolist(),h
if __name__=='__main__':
    reps=sorted({pickle.load(open(f,'rb'))['rep'] for f in glob.glob(M+'/artifacts/phases-20261228/inputs/pythia-1.4b__*.pkl')}-{data.REPLACEMENT})
    with mp.Pool(3) as p: R=p.map(one,reps,1)
    print(pd.DataFrame([r[:9] for r in R],columns='replacement settings identical max_diff largest_median_diff min_corr missing_ckpt cuts_found worst'.split()).to_string())
    H=pd.concat([r[9] for r in R]).drop_duplicates(['task','model','at','variant']); H['early']=H.step<=8000; print(H.groupby(['kind','early']).found.mean().round(2))
