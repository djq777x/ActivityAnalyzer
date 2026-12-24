from compare import *
from datetime import datetime
def main():
 for cam in cams:
  assert set(folds.loc[cam].train.split()+[cam,folds.loc[cam].val])==set(cams)
 parse=lambda v:datetime.strptime(v[4:],'%Y%m%d%H%M%S')
 assert all(abs((parse(v)-parse(w)).total_seconds())>=600 for v,w in itertools.combinations(vs,2) if v[:3]==w[:3])
 a=pd.read_csv(folder(6)/'trajectories.csv.gz')
 rows=[]
 for cam in cams:
  for q in cats:
   v=next(v for v in vs if v[:3]==cam)
   for j in range(4):
    model=predictor(cam,42,'N5')
    z=a[(a.video==v)&(a['mode']=='N5')&(a.seed==42)&(a.k==24)&(a.target==q)&(a.task==T[j])&~a.adaptive].iloc[0]
    expected=ast.literal_eval(z.ids);opened=[]
    def read(i):
     assert i==expected[len(opened)]
     opened.append(i)
     return unit(v,q,i)
    e=World(v,q,v,reader=read);h,p,c,b,gaps,tr,ms=policy(e,24,j,'N5',model=model)
    assert tuple(opened)==h==expected
    assert all(set(range(int(l//5),int(np.ceil(r/5))))<=set(h) for l,r in p)
    assert all(len(d['pool'])==3 and not set(d['pool']).intersection(d['seen']) for d in tr)
    rows.append(dict(cam=cam,task=T[j],target=q,selected_only=True,unique=len(set(h)),steps=len(tr),no_bridge=True))
 save(0,'dependency_test',rows)
 d=pd.read_csv(folder(2)/'chain.csv');d=d[(d.method=='TES-V2')&(d.version=='E5')]
 d['sampling_miss']=~d.hit;d['classification_gap']=d.hit&~d.classification
 d['unmatched_positive']=d.classification&~d.matched
 save(2,'stages',d.groupby('k')[['hit','track','classification','matched','sampling_miss','classification_gap','unmatched_positive','split','merged']].sum().reset_index())
 z=pd.read_csv(folder(2)/'queries.csv');z=z[z['gt']==0]
 save(2,'negative',z.groupby(['k','version','method']).empty_fp.agg(['size','mean']).reset_index())
 # Compare original scores recorded in the baseline cache with new replay
 b=pd.read_csv(folder(0)/'baseline.csv')
 assert b.agree.all()
 print('verified',len(rows))
if __name__=='__main__':main()
