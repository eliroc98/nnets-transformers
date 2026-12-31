"""Zero and global mean at .95, like the other two: is it the threshold or the replacement? Random networks: the 5 draws of the radar. usage: same_threshold.py MAIN"""
import sys,json,subprocess,pandas as pd
from pathlib import Path
M=Path(sys.argv[1]); H=Path(__file__).resolve().parent; O=H.parent; W=H/'same_threshold'; J=[]
C=dict(global_mean=('mean_noising_global-valid-position-mean-v1','mean/noising/global-valid-position-mean-v1'))
for n,(f,r) in C.items():
    d=pd.read_parquet(O/'networks'/f'{f}.parquet'); d=d[d.threshold.round(2)==.95]; (W/n).mkdir(parents=True,exist_ok=True); d.to_parquet(W/n/'graph_chance.parquet')
    J.append(subprocess.Popen([sys.executable,'-m','nnets_transformer.phases','graph','--exports',str(M/'exports/full'),'--phases',str(O),'--output',str(W/n),'--replacement',r,'--threshold','.95','--vertices','active','--inputs',str(M/'artifacts/active-vertices-20261230/inputs/active_positive'),'--log-root',str(M/'artifacts/active-vertices-20261230/logs')],stdout=open(W/n/'graph.txt','w'),stderr=subprocess.STDOUT))
print('exit',[j.wait() for j in J])
for g in ('All metrics','Topology','Hub composition'):
    for n,f in dict(global_mean=W/'global_mean',position_mean=H/'position-mean_0.95',resampled=H/'resampled-donor_0.95').items():
        s=json.loads((f/'graph_similarity.json').read_text()); q=s[g]['any two']; print(f'{g:16}{n:14}',{k:(round((v['neither']-v['same_size'])/q,2),round((v['neither']-v['same_task'])/q,2)) for k,v in s[g].items() if isinstance(v,dict)},'(size, task)')
