from evaluate_clad import put,O,pd,np,split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
f=pd.read_csv(O/'fixed_queries.csv')
st=pd.read_csv(O/'stopped_queries.csv')
a=pd.read_csv(O/'decision_trace.csv')
assert not f.duplicated(['video','task','target','seed','budget','policy']).any()
assert (a['n']<=6).all() and (a.regret>=-1e-7).all() and (a[a.policy=='P7'].regret<1e-7).all()
assert (f.AE==f.fp+f.fn-2*f.cancel).all()
for d in [f,st]:
 d['one_x']=d.video.map(split.one_x)
 d['zero']=(d.used==0).astype(int)
 d['one']=(d.used==1).astype(int)
 d['coverage']=1-d.abstain
 d['yes']=d.positive*d.truth
 d['no']=(1-d.positive)*(1-d.truth)*d.coverage
 d['false_alarm']=d.positive*(1-d.truth)
 d['miss']=(1-d.positive)*d.truth*d.coverage
 d['exact']=(d.AE==0).astype(int)
 d['hit_positive']=d.truth*d.positive
 d['early']=d.get('early',0)
 d['wrong']=d.get('wrong',0)
 d['worse']=d.get('worse',0)
 d['delta']=d.get('delta',0)
def report(d,more=[]):
 keys=['subset','policy','budget','task']+more
 results=[]
 for scope in ['all','positive']:
  tmp=d if scope=='all' else d[(d.truth==1)&(d.task!='existence')]
  # Seed means within video and class, then equal-weight video means.
  cols=['used','fraction','seconds','zero','one','loss','F10','F30','F50','AE','sq','cancel','exact','exact_cancel','fragmented','truth','yes','no','false_alarm','miss','coverage','abstain','early','wrong','worse','delta']
  unit=tmp.groupby(list(dict.fromkeys(keys+['video','target'])))[cols].mean().reset_index()
  video=unit.groupby(list(dict.fromkeys(keys+['video'])))[cols].mean().reset_index()
  y=video.groupby(keys)[cols].mean()
  y['videos']=video.groupby(keys).size()
  y['loss_sd']=video.groupby(keys).loss.std()
  y['RMSE']=np.sqrt(y.sq)
  y['wrong_given_early']=y.wrong/y.early.replace(0,np.nan)
  y['accuracy']=(y.yes+y.no)/y.coverage
  y['sensitivity']=y.yes/(y.yes+y.miss)
  y['specificity']=y.no/(y.no+y.false_alarm)
  y['ex_F1']=2*y.yes/(2*y.yes+y.false_alarm+y.miss)
  y['unconditional_positive_recall']=y.yes/y.truth
  y=y.reset_index()
  y.loc[y.task!='existence',['accuracy','sensitivity','specificity','ex_F1','coverage','abstain','unconditional_positive_recall']]=np.nan
  y.loc[y.task!='location',['F10','F30','F50']]=np.nan
  y.loc[y.task!='count',['RMSE','AE','exact','exact_cancel','cancel']]=np.nan
  results.append(y.assign(scope=scope))
 return pd.concat(results,ignore_index=True)
main=report(f)
put(main,'policy_comparison');put(report(f,['video']),'per_video_results');put(report(f,['target']),'per_class_results')
put(report(f[f.one_x]),'one_x_sensitivity')
stop=report(st);put(stop,'stop_analysis')
put(report(f[f.seed>0],['seed']),'seed_variation')
# Differences at common original video; negative is lower loss.
per=report(f,['video'])
keys=['subset','scope','budget','task','video']
pivot=per.pivot(index=keys,columns='policy',values='loss').dropna(subset=['P6'])
for p in ['P3','P4','P5','P7']:pivot['P6_minus_'+p]=pivot.P6-pivot[p]
put(pivot.reset_index(),'paired_differences')
a['all_tied']=a.ties==a.n
a['single']=a.n==1
a['tie']=a.ties>1
a['unique_hit']=a.hit.where((a.ties==1)&(a.n>1))
a['partial_hit']=a.hit.where((a.ties>1)&(a.ties<a.n))
a['informative_hit']=a.hit.where(a.ties<a.n)
a['negative']=a.gain<0
a['less_six']=a.n<6
a['risk_error']=a.R-a.before
g=['subset','video','task','policy','budget','seed']
z=a.groupby(g)[['risk_mae','value_mae','rho','regret','spread','best','gain','all_tied','single','tie','hit','unique_hit','partial_hit','informative_hit','negative','less_six']].mean()
def corr(x,y):return x.rank().corr(y.rank()) if x.nunique()>1 and y.nunique()>1 else np.nan
z['risk_spearman']=[corr(h.R,h.before) for _,h in a.groupby(g)]
z['risk_abs_error_vs_regret']=[corr(h.risk_error.abs(),h.regret) for _,h in a.groupby(g)]
z['steps']=a.groupby(g).size()
z=z.reset_index()
put(z,'oracle_regret_results')
u=z[z.policy=='P6']
put(u[g+['steps','risk_mae','risk_spearman','risk_abs_error_vs_regret']],'risk_prediction_results')
put(u,'action_value_results')
agg=z.groupby(g[:-1]).mean(numeric_only=True).reset_index()
put(agg.groupby(['subset','task','policy','budget']).mean(numeric_only=True).reset_index(),'action_summary')
# Predefined representative case: longest primary test video.
v=split[split.split=='test'].duration.idxmax()
sample=a[(a.video==v)&(a.task=='location')&(a.target=='eating')&(a.budget==40)&(a.seed.isin([42,0]))]
put(sample,'representative_trace')
fig,axs=plt.subplots(1,3,figsize=(13,4.8))
for ax,task,measure,label in zip(axs,['location','count','existence'],['F10','AE','unconditional_positive_recall'],['Localization F1 @ 0.1','Count MAE','Positive recall incl. abstention']):
 scope='all' if task=='existence' else 'positive'
 for frame,adaptive in [(main,False),(stop,True)]:
  for p,d in frame[(frame.subset=='test')&(frame.scope==scope)&(frame.task==task)].groupby('policy'):
   if p=='P8':ax.axhline(d[measure].iloc[0],ls=':',c='grey',label='P8 (100%)')
   else:ax.plot(d.fraction*100,d[measure],marker='o',lw=2 if p in ['P6','P7'] else 1,ls='--' if adaptive else '-',label=p+(' STOP' if adaptive else ''))
 ax.grid(alpha=.2);ax.set_xlabel('Observed time (%)');ax.set_title(label)
fig.legend(*axs[0].get_legend_handles_labels(),ncol=5,loc='lower center',frameon=False);fig.tight_layout(rect=(0,.15,1,1));fig.savefig(O/'cost_curve.png',dpi=160)
fig,ax=plt.subplots(figsize=(10,3.8))
for ix,(p,d) in enumerate(sample.groupby('policy')):
 for row in d.itertuples():
  ax.barh(ix,5,left=5*row.window,color='#207e8b' if row.action=='Expand' else '#dc853b')
 for i in __import__('ast').literal_eval(d.iloc[0].observed):ax.barh(ix,5,left=5*i,color='#bcc7cf')
ax.set_yticks(range(sample.policy.nunique()),sorted(sample.policy.unique()))
ax.set_title(v+' / eating / 40%    Gray: initial    Orange: explore    Teal: expand')
ax.set_xlabel('Time (s)');fig.tight_layout();fig.savefig(O/'trajectory.png',dpi=160)
print('completed',O,len(f),len(a),flush=True)
