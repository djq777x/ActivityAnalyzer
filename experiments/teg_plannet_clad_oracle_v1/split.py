from pathlib import Path
import numpy as np,pandas as pd,json
O=Path(__file__).resolve().parent
A=O.parent/'clad_sampling'
classes=['eating','drinking','pouring','stirring']
d=pd.read_csv(A/'results/video_metadata.csv').sort_values('video').set_index('video')
e=pd.read_csv(A/'results/normalized_events.csv').query("rule=='majority'")
assert d.sha256.nunique()==len(d)==62 and len(e)==378
n=e.groupby(['video','task']).size().unstack(fill_value=0).reindex(d.index,fill_value=0)[classes]
x=np.column_stack([n,n>0,d.duration,d.step==1,*[d.duration>=z for z in (25,50,100,150)]])
rng=np.random.default_rng(42)
best=np.inf
for j in range(5000):
 order=rng.permutation(len(d))
 parts=np.split(order,[36,49])
 if any((x[t,:4].sum(0)==0).any() for t in parts):continue
 cost=sum(np.mean(((x[t].sum(0)-x.mean(0)*len(t))/np.maximum(1,x.mean(0)*len(t)))**2) for t in parts)
 if cost<best:best=cost;chosen=parts
for t,label in zip(chosen,['train','validation','test']):d.loc[d.index[t],'split']=label
for b in [10,20,40]:d['K'+str(b)]=(d.duration*b/500).astype(int)
d['one_x']=d.step==1
z=d[['split','duration','frames','sha256','step','one_x','K10','K20','K40']].join(n)
alt=O/'video_only';alt.mkdir(exist_ok=True)
z.to_csv(alt/'dataset_split.csv')
import os
base=Path(os.getenv('CLAD_ROOT','C:/CLAD_Experiment'))/'datasets/CLAD/annotations/Annotations'
groups={p.parent.name:''.join(sorted(a.strip().replace('Subject','') for a in p.read_text().splitlines() if a.strip())) for p in base.rglob('IDs_of_Involved_Subjects.txt')}
assert len(groups)==62
z=z.copy();z['subjects']=[groups[v] for v in z.index]
z['split']=z.subjects.map({'1':'train','2':'train','12':'train','3':'test','4':'validation','45':'validation','13':'bridge','34':'bridge','35':'bridge'})
assert not z.split.isna().any()
for subset in ['train','validation','test']:
 assert set(''.join(z.loc[z.split==subset,'subjects']))=={'train':set('12'),'validation':set('45'),'test':set('3')}[subset]
z.to_csv(O/'dataset_split.csv')
rows=[]
for s,g in z.groupby('split'):
 for c in classes:rows.append(dict(split=s,target=c,videos=len(g),events=g[c].sum(),positive=(g[c]>0).sum(),negative=(g[c]==0).sum()))
print(pd.DataFrame(rows));pd.DataFrame(rows).to_csv(O/'annotation_statistics.csv',index=False)
print(z.groupby('split').one_x.sum(),z.loc['video_25','split'])
print(z.query("split=='test'")[['duration','K10','K20','K40']])
