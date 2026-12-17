from base import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
lock=json.loads((D/'selection.json').read_text())
q=pd.read_csv(D/'trajectories.csv')
ref=pd.read_csv(O/'fixed_queries.csv').query("subset=='test' and policy in ['P3','P5','P7']")
q['policy']=q.weight.map(lambda x:'L'+str(float(x)))
q=pd.concat([q,ref],ignore_index=True)
q['answered']=1-q.abstain
q['pos_hit']=q.positive.where(q.truth==1)
assert q.groupby(['video','budget']).seconds.nunique().max()==1
r=[]
for scope,g in [('all',q),('positive',q[(q.truth==1)&(q.task!='existence')])]:
 keys=['video','policy','budget','task','seed']
 cols=['F10','F30','F50','AE','sq','cancel','fragmented','exact_cancel','fraction','seconds','used','loss','answered','pos_hit']
 r.append(g.groupby(keys)[cols].mean().reset_index().assign(scope=scope))
seed=pd.concat(r,ignore_index=True)
seed.loc[seed.task!='location',['F10','F30','F50']]=np.nan
seed.loc[seed.task!='count',['AE','sq','cancel','fragmented','exact_cancel']]=np.nan
seed.loc[seed.task!='existence',['answered','pos_hit']]=np.nan
idx=['scope','task','budget','policy']
per=seed.groupby(idx+['video'])[cols].mean().reset_index()
macro=per.groupby(idx)[cols].mean()
macro['videos']=per.groupby(idx).size()
macro['video_sd']=per.groupby(idx).loss.std()
macro['seed_sd']=seed.groupby(idx+['seed']).loss.mean().groupby(level=[0,1,2,3]).std()
for data,name in [(seed.groupby(idx+['seed'])[cols].mean().reset_index(),'by_seed'),(per,'per_video'),(macro.reset_index(),'policy_comparison')]:
 data['RMSE']=np.sqrt(data.sq);save(data,name)
s=pd.read_csv(cache/'steps.csv.gz')
s['unique_hit']=s.hit.where(s.status=='unique')
s['partial_hit']=s.hit.where(s.status=='partial')
s['informative_hit']=s.hit.where(s.valid==1)
s['informative_regret']=s.regret.where(s.valid==1)
s['negative']=s.gain<0
for kind in ['unique','partial','all']:s[kind]=s.status==kind
keys=['track','task','budget','weight']
ms=['value_mae','pair_acc','rho','unique_hit','partial_hit','informative_hit','hit','regret','informative_regret','risk_mae','valid','all','partial','unique','negative']
by=s.groupby(keys+['video','seed'])[ms].mean().reset_index()
z=by.groupby(keys+['video'])[ms].mean().reset_index()
save(z,'ranking_per_video')
rank=z.groupby(keys)[ms].mean()
rank['videos']=z.groupby(keys).size();rank['unique_videos']=z.groupby(keys).unique_hit.count()
save(rank.reset_index(),'ranking_comparison')
counts=s[(s.track=='same')&(s.weight==0)&(s.seed==42)].groupby(['task','budget','status']).size().rename('states').reset_index()
save(counts,'state_counts')
a=per.pivot(index=['video','scope','task','budget'],columns='policy',values='loss').reset_index()
for w in lock['weights'][1:]:
 a['L'+str(w)+'_minus_A2']=a['L'+str(w)]-a['L0.0']
 a['L'+str(w)+'_minus_oracle']=a['L'+str(w)]-a.P7
save(a,'paired_loss')
h=pd.read_csv(D/'history.csv')
fig,axs=plt.subplots(1,3,figsize=(13,4))
for w,g in h.groupby('weight'):
 for ax,metric in zip(axs,['train','val_huber','val_rank']):
  for j,(_,d) in enumerate(g.groupby('seed')):
   ax.plot(d.epoch,d[metric],color='C'+str(lock['weights'].index(w)),alpha=.65,label=str(w) if j==0 else None)
for ax,title in zip(axs,['Train total (log)','Validation Huber','Validation ranking']):
 ax.set_title(title);ax.set_xlabel('Epoch');ax.grid(alpha=.2)
axs[0].set_yscale('log');axs[0].legend(title='lambda');fig.tight_layout();fig.savefig(D/'training.png',dpi=145)
fig,axs=plt.subplots(1,3,figsize=(13,4.5))
for policy in ['L0.0','L0.01','L0.1','L0.5','L1.0','P7']:
 for ax,t,m in [(axs[1],'location','F10'),(axs[2],'count','AE')]:
  d=macro.reset_index().query("scope=='positive' and task==@t and policy==@policy")
  ax.plot(d.budget,d[m],marker='o',label=policy)
 if policy!='P7':
  d=rank.reset_index().query("track=='same' and task=='location' and weight=="+policy[1:])
  axs[0].plot(d.budget,d.pair_acc,marker='o')
for ax,title in zip(axs,['Pair accuracy / matched states','Localization F1 @ 0.1','Count MAE']):
 ax.set_title(title);ax.set_xlabel('Budget (%)');ax.set_xticks([10,20,40]);ax.grid(alpha=.2)
fig.legend(*axs[1].get_legend_handles_labels(),ncol=6,loc='lower center',frameon=False);fig.tight_layout(rect=(0,.1,1,1));fig.savefig(D/'comparison.png',dpi=155)
print('tables complete',D)

