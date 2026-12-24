from sim import *
def run():
 s=pd.read_csv(folder(3)/'states.csv.gz')
 paths=pd.read_csv(folder(3)/'observations.csv.gz').set_index('sid')
 gains=pd.read_csv(folder(3)/'all_gains.csv.gz').set_index('sid')
 rows=[];links=[]
 for (v,q),d in s[s.pool=='base'].groupby(['video','target']):
  e=World(v,q,v);t=gt(v,q)
  for sid,a in d.groupby('sid'):
   h=ast.literal_eval(paths.loc[sid,'h']);z=gains.loc[sid].set_index('window');R=state(e,h,t)
   for j in set(T.index(x) for x in a.task):
    m,opt,more,allw=e.poolx(h)
    for name,candidates in [('base',m),('extended',more),('all',allw)]:
     g=z.loc[list(candidates),T[j]].values
     u=candidates[np.argmax(g)]
     rr=R[j];B=[max(0,float(max(g)))];new=h+(u,)
     for step in range(1,min(3,24-len(h))):
      options=e.pool(new) if name=='base' else e.poolx(new)[2]
      after=[state(e,new+(w,),t)[j] for w in options];u=options[np.argmin(after)]
      new+=(u,);B.append(max(B[-1],rr-min(after)))
     for step,b in enumerate(B):rows.append((sid,T[j],name,step+1,b))
    for code,i in dict(opt,stop=-1,no_op=-1).items():
     if i!=None:links.append((sid,T[j],code,0 if i<0 else z.loc[i,T[j]]))
  print(v,q,len(rows),flush=True)
 data=pd.DataFrame(rows,columns=['sid','task','pool','depth','gain'])
 data.to_csv(folder(3)/'beam.csv.gz',index=False)
 save(3,'beam_summary',data.groupby(['task','pool','depth']).gain.agg(['size','mean','max']).reset_index())
 save(3,'action_families',pd.DataFrame(links,columns=['sid','task','action','gain']).groupby(['task','action']).gain.agg(['size','mean','std']).reset_index())
if __name__=='__main__':run()
