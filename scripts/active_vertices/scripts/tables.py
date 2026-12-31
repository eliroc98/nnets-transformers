"""The four tables of the paper that depend on the networks, as LaTeX with the layout, caption and label of main.tex and new numbers. Captions are copied as they are.
usage: tables.py ROOT MAIN_TEX OUT_FOLDER OLDER_TEX ; OLDER_TEX gives the layout of tables that MAIN_TEX no longer has ; ROOT is a results folder"""
import sys,re,json,numpy as np,pandas as pd; from pathlib import Path
from nnets_transformer.phases.graph import KINDS; from nnets_transformer.phases.between_page import transitions,counted; from nnets_transformer.phases.lead import progress,halves
R,TEX,D=map(Path,sys.argv[1:4]); D.mkdir(parents=True,exist_ok=True); OLDC=any(w in sys.argv[1] for w in ('check_all','phases-first')); C=['global-mean_0.85' if OLDC else 'global-mean_0.50','position-mean_0.95','resampled-donor_0.95' if OLDC else 'resampled-donor_0.90']; tex=TEX.read_text(); older=Path(sys.argv[4]).read_text(); read=lambda n,f:pd.read_parquet(R/'configurations'/n/f'{f}.parquet')
def fmt(v,d=2): s=f'{v:.{d}f}'; return s[1:] if float(s)==0 and s[0]=='-' else s
def table(label):
    tex=globals()['tex'] if '\\label{'+label+'}' in globals()['tex'] else older; at=tex.index('\\label{'+label+'}'); a=tex.rindex('\\begin{table}',0,at); a=tex.rindex('\n',0,a)+1; b=tex.index('\\end{table}',at)+len('\\end{table}'); return tex[a:b]
def fill(text,row,values,nth=0):
    """Replace the last cells of the nth row that contains `row`, keeping the column widths."""
    lines=text.split('\n'); at=[i for i,l in enumerate(lines) if row in l and '&' in l][nth]; body,end=lines[at].rsplit('\\\\',1); cells=body.split('&'); assert len(cells)>len(values)
    for j,v in enumerate(values):
        old=cells[len(cells)-len(values)+j]; new=' '+v; cells[len(cells)-len(values)+j]=new+' '*max(len(old)-len(new),1)
    lines[at]='&'.join(cells)+'\\\\'+end; return '\n'.join(lines)
def relabel(text):
    """Thresholds of the main configuration and of the resampled donor in row names and column heads."""
    if OLDC: return text
    out=[]
    for l in text.split('\n'):
        l=l.replace('Global mean, 0.85','Global mean, 0.50').replace('Resampled donor, 0.95','Resampled donor, 0.90')
        if '\\textbf{0.85 (main)}' in l: i=l.rindex('\\textbf{0.95}'); assert l.count('\\textbf{0.95}')==2; l=(l[:i]+'\\textbf{0.90}'+l[i+len('\\textbf{0.95}'):]).replace('0.85 (main)','0.50 (main)')
        out.append(l)
    return '\n'.join(out)
num=lambda v:f'${v}$' if v.startswith('-') else v
# 1. network first
t=table('tab:network-first')
for n,l in zip(C,('Global mean, 0.85','Position mean, 0.95','Resampled donor, 0.95')):
    h=halves(progress(read(n,'graph_series')),read(n,'graph_phases').drop_duplicates(['task','model','phase'])); d=h.dropna(); r=[q.graph.rank().corr(q.score.rank()) for _,q in d.groupby('model') if len(q)>=3 and q.graph.nunique()>1 and q.score.nunique()>1]
    t=fill(t,l,[f'{d.graph.median():.0f}',f'{d.score.median():.0f}',str((d.graph<d.score).sum()),str((d.graph==d.score).sum()),f'{h.graph_at_rise.median()*100:.0f}\\%',f'${fmt(np.mean(r))}$'])
(D/'tab-network-first.tex').write_text(relabel(t)+'\n')
# 2. prompts
t=table('tab:prompts'); K=['induction','ioi','sva','gendered_pronoun','greater_than']; V=pd.read_csv(R/'replacement_check/prompts.csv',index_col=0).different_token; t=fill(t,'Prompt variation',[fmt(V[k]) for k in K])
for l,f in (('Position mean','position-mean_0.95'),('Resampled donor','resampled-donor_0.95'),('Global mean','same_threshold/global_mean')): s=read(f,'graph_series'); e=s[s.step>=51000].groupby(['model','task']).edges_per_node.mean().unstack().median(); t=fill(t,l,[fmt(e[k],1) for k in K])
(D/'tab-prompts.tex').write_text(relabel(t)+'\n')
# 3. hub identity (as hubs/table.py; the last column from hubs/position.txt)
t=table('tab:hub-identity'); G={'out_strength':'send','closeness_out':'send','in_strength':'receive','closeness_in':'receive','pagerank':'receive','betweenness':'between'}; deep={(a,b,g):v for a,b,g,v in re.findall(r"\('([^']+)', '([^']+)'\) (\w+) kept (-?[\d.]+)",(R/'hubs/position.txt').read_text())}
B={n:pd.read_parquet(R/f'hubs/{n}_elbow_between.parquet').dropna(subset=['between','inside','chance']) for n in C}
for i,(a,b) in enumerate((('Start','Fast rise'),('Fast rise','Slow rise'),('Slow rise','Plateau'))):
    for g,l in (('send','Sending'),('between','Betweenness'),('receive','Receiving')):
        v=[]
        for n in C: x=B[n]; q=x[(x.j==x.i+1)&(x.a==a)&(x.b==b)&(x.metric.map(G)==g)&x.own].groupby(['model','task'])[['between','inside','chance']].mean().groupby('model').mean().mean(); k=x[(x.j==x.i+1)&(x.a==a)&(x.b==b)&(x.metric.map(G)==g)&x.own].groupby(['task','model']).ngroups; few=k<5 and not OLDC; v.append('--' if few else fmt((q['between']-q.chance)/(q.inside-q.chance))); print(n,a,b,g,'settings',k,'' if not few else 'too few, shown as --: '+fmt((q['between']-q.chance)/(q.inside-q.chance))) if g=='between' else None
        t=fill(t,'& '+l,['--' if w=='--' else num(w) for w in v]+['--' if v[0]=='--' else num(fmt(float(deep[a,b,g])))],i)
t=t.replace('The last column also preserves approximate depth in the reference distribution.}','The last column also preserves approximate depth in the reference distribution. A dash marks a transition for which fewer than five settings have betweenness hubs in both phases.}') if not OLDC else t; (D/'tab-hub-identity.tex').write_text(relabel(t)+'\n')
# 4. summary
t=table('tab:rq3-summary'); P=[('start and fast rise','Start','Fast rise'),('fast and slow rise','Fast rise','Slow rise'),('slow rise and plateau','Slow rise','Plateau')]; sim={n:json.loads((R/'configurations'/n/'graph_similarity.json').read_text())['All metrics'] for n in C}; Z={}
for n in C: b=read(n,'graph_between'); b=b[(b.group=='All metrics')&(b.over=='both')&(b.a.map(KINDS.index)<b.b.map(KINDS.index))].set_index(['a','b']); Z[n]=b[['extra','swapped']]/sim[n]['any two']
for l,a,b in P: t=fill(t,'$\\Delta$, '+l,[num(fmt(Z[n].extra[a,b])) for n in C])
t=fill(t,'Largest change of',[fmt((Z[n].extra-Z[n].swapped).abs().max()) for n in C]); L={n:counted(transitions(read(n,'graph_changes'),read(n,'graph_phases')[['task','model','phase','kind']]),'level').reset_index() for n in C}
for l,m,a,b in (('Median in-closeness','closeness_in / chance (median)','Fast rise','Slow rise'),('Edges per vertex','edges_per_node','Slow rise','Plateau'),('Feed-forward in-strength','hub comp: in_strength/mlp.post','Slow rise','Plateau')):
    v=[]
    for n in C: q=L[n]; q=q[(q.metric==m)&(q.a==a)&(q.b==b)].iloc[0]; v.append(f'{int(q.up)}$\\uparrow$ {int(q.down)}$\\downarrow$')
    t=fill(t,l,v)
t=fill(t,'Kinds of phase in which size',[str(sum(sim[n][k]['same_size']<sim[n][k]['same_task'] for k in KINDS if k in sim[n])) for n in C]); own=dict(re.findall(r'^(\S+) all \d+ whole set p \S+ passing corrected \[(.*)\]$',(R/'configurations/compare.txt').read_text(),re.M)); t=fill(t,'Measures that follow',[str(own[n].count('(\'') or own[n].count('("')) for n in C])
t=t if OLDC else t.replace('Measures that follow their own task (of 58)','Measures that follow their own task (of 48 or 50)'); (D/'tab-rq3-summary.tex').write_text(relabel(t)+'\n'); print('4 tables')
