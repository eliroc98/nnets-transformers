"""Control: hub results of the changed code over all vertices against the saved ones, rows matched by setting and measure (settings are saved in the order they finish).
usage: verify_hubs.py MAIN"""
import sys,pandas as pd,numpy as np
from pathlib import Path
A=Path(sys.argv[1])/'artifacts'; new,old=A/'active-vertices-20261230/check_all/hubs',A/'phases-first-20261229/hubs'
for f in sorted(new.glob('*.parquet')):
    a,b=pd.read_parquet(f),pd.read_parquet(old/f.name)
    if 'between' in f.name:  # the phases of other tasks come in the order the settings finished, in the old code too, so their random draws (chance) change from run to run
        for own in (True,False):
            s=['task','model','metric','i','j','a','b','between_','inside_']; x,y=(z[z.own==own].assign(between_=z.between.round(9).fillna(-1),inside_=z.inside.round(9).fillna(-1)).sort_values([*s,'chance'],kind='stable').reset_index(drop=True) for z in (a,b))
            d=(x.chance-y.chance).abs(); print(f.name,'own phases' if own else 'other tasks',len(x),'rows; everything but chance the same:',x[s].equals(y[s]),'; missing',int((x.between_==-1).sum()),'; chance: gaps same',(x.chance.isna()==y.chance.isna()).all(),', largest difference',d.max(),', mean difference',(x.chance-y.chance).mean())
        continue
    if 'active' in a and 'active' not in b: a=a[a.share>0]
    k=[c for c in ('task','model','a_task','b_task','task_a','task_b','metric') if c in b]; a,b=(x[list(b)].assign(n=x.groupby(k).cumcount()).sort_values([*k,'n'],kind='stable').reset_index(drop=True) for x in (a,b))
    if a.shape!=b.shape: print(f.name,'SHAPE',a.shape,b.shape); continue
    d=[float((a[c]-b[c]).abs().max()) for c in b if pd.api.types.is_float_dtype(b[c])]; other=[c for c in b if not pd.api.types.is_float_dtype(b[c]) and (a[c].astype(str)!=b[c].astype(str)).any()]
    gaps=all((a[c].isna()==b[c].isna()).all() for c in b); print(f.name,len(a),'rows; largest difference',np.nanmax(d),'; other columns that differ',other,'; gaps same',gaps)
