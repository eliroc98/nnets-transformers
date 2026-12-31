"""Jaccard overlap of the hubs of every two checkpoints, for each setting and centrality. usage: matrices.py MAIN NAME REPLACEMENT THRESHOLD -> NAME_elbow_matrices.pkl"""
from run import *; import pickle
if __name__=='__main__':
    S={(s['task'],s['model']):s['frame'] for s in data.load(E)}; rep=Repository([E]); J=[]
    for row,tr,_ in rq._each_setting(rep,REP,lambda e,t:0):
        k=row.task,row.model.split('/')[-1]
        if k in S: J.append((row.export_id,tr,*k,S[k].step.tolist()))
    J.sort(key=lambda j:rq.model_size_key(j[3]),reverse=True)
    with mp.get_context('spawn').Pool(4) as p: H=dict(p.imap_unordered(read,J,1))
    pickle.dump({k:dict(steps=S[k].step.tolist(),**{m:h.jaccard(x,x).astype('float32') for m,(x,_,_) in H[k].items()}) for k in H},open(O/f'hubs/{NAME}_matrices.pkl','wb')); print(len(H))
