from train_rank import *
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evaluate import bench
z=pd.read_csv(cache/'steps.csv.gz')
q=pd.read_csv(D/'trajectories.csv')
assert not q.duplicated(['video','target','task','budget','weight','seed']).any()
assert (q.AE==q.fp+q.fn-2*q.cancel).all()
s=z[z.track=='same']
assert s.groupby(['video','target','task','budget','step']).size().eq(15).all()
assert s.groupby(['video','target','task','budget','step'])[['loss','pairs','n','status']].nunique().max().max()==1
assert s[s.status=='all'].pair_acc.isna().all()
assert set(z.n).issubset({2,3,4,5,6})
save(z[(z.video==split[split.split=='test'].duration.idxmax())&(z.target=='eating')&(z.budget==40)&(z.task=='location')&(z.seed==42)],'example_steps')
v=split[split.split=='test'].duration.idxmax();c='eating'
e=dataset()[v,c];k=int(split.loc[v,'K40']);first=k//2
s=e.state(initial(e,first,sensor(truth(v,c),e.d)))
pool=e.pool(s,1,k-first)
nets={(w,i):get(w,i) for i in seeds for w in weights}
bench(nets,e,s,'location',k,pool)
print(D,len(q),len(z),v)

