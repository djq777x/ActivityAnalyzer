"""Secondary measurement only. Never join across unobserved windows."""
from environment import *
import ast
def continuous(e,ids):
 t=pts(V/(e.v+'.mp4'));prev=set(ids)
 a=[]
 for i in ids:
  first=t[np.searchsorted(t,5*i)]
  for l,r,c in e.observe(i):
   if i-1 in prev and abs(l-first)<=1e-6:l=5*i
   a.append((l,r))
 return merge(a)
def main():
 df=pd.read_csv('sampling.csv')
 rows=[]
 for v in df.video.unique():
  for e,t in envs(v):
   for k in conf['K']:
    for name in ['Full','Uniform','TES-V2','TES-noSub']:
     if name=='Full':ids=np.flatnonzero(valid(v)).tolist()
     else:ids=ast.literal_eval(df.loc[(df.video==v)&(df.k==k)&(df.task==e.q)&(df.method==name),'ids'].item())
     for mode,p in [('touch',e.view(ids)[0]),('first_pts',continuous(e,ids))]:
      for l,r in p:
       assert set(range(int(l//5),int(np.ceil(r/5))))<=set(ids)
      rows.append(dict(video=v,target=e.q,k=k,policy=name,mode=mode,**assess(p,t,2)))
 z=pd.DataFrame(rows)
 z.to_csv('boundary_sensitivity.csv',index=False)
 a=z.groupby(['policy','k','mode'])[['tp','pred','actual','AE','occupied_error']].sum().reset_index()
 a['microF10']=2*a.tp/(a.pred+a.actual);a['MAE']=a.AE/60;a['mean_occupancy_error']=a.occupied_error/60
 a.to_csv('boundary_summary.csv',index=False)
if __name__=='__main__':main()
