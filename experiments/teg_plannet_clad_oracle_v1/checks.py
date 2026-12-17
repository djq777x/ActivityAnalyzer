from oracle import *
from evaluate_clad import grade
def test():
 smoke()
 table=pd.read_csv(A/'results/selected_windows.csv')
 groups={k:g.sort_values('rank').window.tolist() for k,g in table[(table.method=='E6')].groupby(['video','task','budget'])}
 rows=[]
 for v in split.index:
  d=split.loc[v].duration
  for c in classes:
   gt=truth(v,c);obs=sensor(gt,d)
   assert merge([p for i in range(int(np.ceil(d/5))) for p in obs(i)])==gt
   for b in [10,20,40]:
    k=int(split.loc[v,'K'+str(b)])
    ids=groups.get((v,c,b/100),[])
    assert len(set(ids))==len(ids)==k
    h=()
    for i in ids:
     h=reveal(h,(i,'Seed'),obs)
     assert all(5*i<=a<z<=5*i+5 for a,z in h[-1][2])
    result=grade(h,gt,'location',d)
    assert result['fraction']<=b/100+1e-8
    rows.append(dict(video=v,target=c,budget=b,**result))
 print('reference selections verified',len(rows),flush=True)
 if (O/'fixed_queries.csv').exists():
  df=pd.read_csv(O/'fixed_queries.csv').query("policy=='P3' and task=='location'")
  z=df.merge(pd.DataFrame(rows),on=['video','target','budget'],suffixes=['','_old'])
  assert len(z)==len(df)
  z['same_set']=[set(json.loads(a))==set(b) for a,b in zip(z.windows,z.windows_old)]
  print(z.groupby('subset').same_set.agg(['sum','count']))
  z[['subset','video','target','budget','same_set','F10','F10_old']].to_csv(O/'feature_recheck.csv',index=False)
if __name__=='__main__':test()
