"""Post-replay verification and paired camera effects."""
from results import *
import ast
def compare(d,keys,filename):
 out=[]
 rng=np.random.default_rng(42)
 for key,z in d.groupby(keys):
  camera=z.groupby('camera')[['loss_delta','cost_delta']].mean()
  assert len(camera)==6
  means=camera.values[rng.integers(6,size=(4000,6))].mean(1)
  row=dict(zip(keys,key))
  for name in camera:
   lo,hi=np.percentile(means[:,list(camera).index(name)],[2.5,97.5])
   row.update({name:camera[name].mean(),name+'_lo':lo,name+'_hi':hi})
   for cam,x in camera[name].items():row[name+'_'+cam]=x
  out.append(row)
 pd.DataFrame(out).to_csv(filename,index=False)
def verification():
 import checks
 checks.lock()
 scans=pd.read_csv('full_scan.csv')
 assert len(scans)==1798 and not scans.duplicated(['video','window']).any()
 assert scans.frames.eq(scans.detector_calls).all() and scans.behavior_calls.eq(scans.calls).all()
 wc=pd.read_csv('windows.csv').query('valid')
 assert scans.merge(wc,on=['video','window','frames']).shape[0]==len(wc)==1798
 tests=[];examples=[]
 for f in pd.read_csv('folds.csv').itertuples():
  assert f.val==cams[(cams.index(f.test)+1)%6]
  assert sorted(f.train.split()+[f.test,f.val])==cams
  for seed in conf['seeds']:
   net,state=load_net(f.test,seed)
   assert sum(p.numel() for p in net.parameters())==17539
   for v in sorted(videos):
    if not v.startswith(f.test):continue
    for e,t in envs(v[:-4]):
     k=24;h=tuple(e.init(12,'TES'));orig=e.observe
     for j in range(3):
      def decision():
       m=e.pool(h);(r,i),g=predict((net,state),e,h,k,j,m)
       return m,r,i,g.tolist(),m[int(g.argmax())],trigger(dict(R=r,I=i,G=g.max()),dict(R=.1,I=.01,G=.01))
      old=decision();seen=[]
      def guarded(i):
       assert i in h,'future evidence requested'
       seen.append(i);return orig(i)
      e.observe=guarded
      labels=project['events']
      try:
       project['events']=[];assert old==decision() and set(seen)==set(h)
      finally:
       project['events']=labels;e.observe=orig
      tests.append(dict(camera=f.test,video=e.v,seed=seed,target=e.q,task=jobs[j],k=k,no_future_access=True))
     if seed==42:
      for start,end in t:
       if e.v=='D16_20260910195858' and abs(start-302.602)<.01 or e.v=='D02_20260910185824' and e.q=='eating':
        for i in np.flatnonzero(e.ok):
         if i*5<end and i*5+5>start:
          parts=orig(i);examples.append([e.v,e.q,start,end,i,len(parts),max((p[2] for p in parts),default=0)])
 pd.DataFrame(tests).to_csv('causal_checks.csv',index=False)
 pd.DataFrame(examples,columns=['video','target','start','end','window','predictions','peak']).to_csv('case_evidence.csv',index=False)
def diagnostics():
 z=pd.read_csv('raw_replay.csv.gz');z=z[(z.scope=='all')&(z.tol==.03)&(z.variant=='A2')&z.tes&(z.init=='TES')]
 idx=['video','task','target','k']
 assert len(z[z.rule=='S0'])==1620 and z.seed.nunique()==3
 a=z.groupby(idx+['rule'])[['loss','used','success']].mean().reset_index()
 y=a.merge(a[a.rule=='S0'][idx+['loss','used']],on=idx,suffixes=('','_fixed'))
 y['loss_delta']=y.loss-y.loss_fixed;y['cost_delta']=y.used-y.used_fixed;y['camera']=y.video.str[:3]
 compare(y,['task','k','rule'],'paired_camera.csv')
 by=z.groupby(['task','k','rule','seed'])[['loss','used','success']].mean()
 by.groupby(level=[0,1,2]).agg(['mean','std']).to_csv('seed_statistics.csv')
 table(z[z.video!=bad],['k','rule','task'],'replay_intact')
 table(z[(z.video!=bad)|(~z.target.isin(['walking','standing','eating']))],['k','rule','task'],'replay_no_ambiguous')
 fixed=pd.read_csv('recognition.csv')
 table(fixed[fixed.video!=bad],['k','policy','task'],'recognition_intact')
 table(fixed[(fixed.video!=bad)|(~fixed.target.isin(['walking','standing','eating']))],['k','policy','task'],'recognition_no_ambiguous')
 table(fixed,['video','policy','k','task'],'fixed_per_video')
 table(fixed,['target','policy','k','task'],'fixed_per_class')
 d=pd.read_csv('sampling.csv')
 rec=[]
 for v in d.video.unique():
  for e,t in envs(v):
   for k in conf['K']:
    for mode in ['TES','Uniform']:
     h=tuple(e.init(k//2,mode))
     for i in range(k//2,k+1):
      p=e.view(h)[0]
      for j,task in enumerate(jobs):rec.append(dict(video=v,target=e.q,task=task,k=k,init=mode,used=i,**assess(p,t,j)))
      if i<k:h+=(e.pool(h,False)[0],)
 simple=pd.DataFrame(rec)
 eq=z[z.rule=='S7'].merge(simple[simple.init=='TES'],on=idx+['used','init'],suffixes=('','_simple'),validate='many_to_one')
 assert len(eq)==1620
 eq['loss_delta']=eq.loss-eq.loss_simple;eq['cost_delta']=0;eq['camera']=eq.test
 compare(eq.groupby(idx+['camera'])[['loss_delta','cost_delta']].mean().reset_index(),['task','k'],'matched_cost.csv')
 eq.to_csv('matched_queries.csv.gz',index=False)
 # submodular difference pooled within camera for equal camera resampling
 pairs=pd.read_csv('selection_differences.csv')
 pairs['camera']=pairs.video.str[:3]
 pairs=pairs.groupby(['camera','k','method','ref'])[['hit','hit_ref','events']].sum().reset_index()
 pairs['loss_delta']=(pairs.hit_ref-pairs.hit)/pairs.events;pairs['cost_delta']=0
 compare(pairs,['k','method','ref'],'sampling_paired.csv')
 summary_rows=[]
 for f in sorted(H.glob('train_D*.csv')):
  u=pd.read_csv(f);r=u.iloc[u.best_epoch.iloc[0]-1].to_dict()
  r['epochs']=len(u);summary_rows.append(r)
 assert len(summary_rows)==72
 pd.DataFrame(summary_rows).to_csv('training_summary.csv',index=False)
if __name__=='__main__':verification();diagnostics()
