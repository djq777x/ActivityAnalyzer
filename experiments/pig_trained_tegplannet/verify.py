import pandas as pd
from pathlib import Path
import ast
p=Path(__file__).resolve().parent
def read(name):return pd.read_csv(p/(name+'.csv'),dtype={'video':str})
x=read('queries')
assert len(x)==40*25
assert (x.used<=x.cap).all()
assert all(len(set(ast.literal_eval(r.windows)))==r.used for r in x.itertuples())
k=['video','label','task','start','budget']
z=x.pivot(index=k,columns='policy',values='windows').dropna(subset=['B1'])
for a in ['B4_R','B4_RIG']:
    for h,b in zip(z.B4,z[a]):
        b=ast.literal_eval(b)
        assert ast.literal_eval(h)[:len(b)]==b
for h,b in zip(z.B3,z.B4):
    h=ast.literal_eval(h);b=ast.literal_eval(b)
    assert h[:len(h)//2]==b[:len(b)//2]
print('Same Uniform / TES',sum(z.B1==z.B2),len(z))
y=read('online')
rows=[]
for r in y.itertuples():
    a=x[(x.video==r.video)&(x.label=='walk')&(x.task=='location')&(x.policy==r.mode)&(x.cap==r.cap)].iloc[0]
    rows.append(dict(policy=r.mode,same_windows=ast.literal_eval(a.windows)==list(ast.literal_eval(r.observed)),same_count=r.events==a.pred,same_frames=r.frames==a.frames))
pd.DataFrame(rows).to_csv(p/'runtime_check.csv',index=False)
print(rows)
for s in ['test','val']:
    d=read(s+'/confusion_counts')
    print(s,d[d.ground.isin(['eat','standing','walk','lying'])].sort_values('count',ascending=False).groupby('ground').head(3))
    v=read(s+'/per_video_metrics')
    print(v[v.behavior=='all_boxes'])
    assert read(s+'/inference_latency').frames.sum()==3600
