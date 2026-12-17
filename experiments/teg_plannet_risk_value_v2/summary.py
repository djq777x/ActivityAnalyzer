from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parent
def put(df,n):df.to_csv(O/(n+'.csv'),index=False,float_format='%.8g',encoding='utf-8-sig')
def calc(d):
 d=d.copy()
 d['sq']=d.count_error**2
 d['early']=d.used<d.cap
 d['exact_cancel']=(d.count_error==0)&(d.cancel>0)
 d['any_cancel']=d.cancel>0
 d['mixed_error']=d.FP+d.FN
 d['refuse']=d.abstain.where(d.task=='existence')
 for name,y,p in [('tp',1,1),('tn',0,0),('fp',0,1),('fn',1,0)]:
  d[name]=((d.truth==y)&(d.answer==p)&(d.abstain==0)).astype(int)
 key=['policy','mode','task','cap']
 measures=['F1_10','F1_30','F1_50','count_error','sq','used','loss','FP','FN','unseen','covered_FN','partial','fragmented','cancel','any_cancel','exact_cancel','mixed_error','refuse','early','wrong','worse','budget','sufficient','low_gain','success']
 measures=[m for m in measures if m in d]
 def aggregate(g):
  z=g[measures].mean()
  z['RMSE']=np.sqrt(z.sq)
  z['coverage']=1-z.refuse
  return z.reset_index()
 per=aggregate(d.groupby(key+['video','seed']))
 per.loc[per.task!='location',['F1_10','F1_30','F1_50']]=np.nan
 per.loc[per.task!='count',['count_error','RMSE']]=np.nan
 for keys in [key+['video','seed'],key]:
  z=d[d.task=='existence'].groupby(keys)[['tp','tn','fp','fn']].sum()
  z['accuracy']=(z.tp+z.tn)/z.sum(axis=1)
  z['sensitivity']=z.tp/(z.tp+z.fn);z['specificity']=z.tn/(z.tn+z.fp)
  z['exist_F1']=2*z.tp/(2*z.tp+z.fp+z.fn)
  if len(keys)==6:per=per.merge(z.reset_index(),on=keys,how='left')
 result=aggregate(per.groupby(key)).merge(z.reset_index(),on=key,how='left')
 result.loc[result.task!='count','RMSE']=np.nan
 result.loc[result.task!='location',['F1_10','F1_30','F1_50']]=np.nan
 for col in ['F1_10','count_error','loss','used']:
  for unit in ['seed','video']:
   sd=per.groupby(key+[unit])[col].mean().groupby(level=[0,1,2,3]).std().rename(col+'_'+unit+'_sd')
   result=result.merge(sd.reset_index(),on=key)
 result['wrong_given_stop']=result.wrong/result.early.replace(0,np.nan)
 return per,result
fixed=pd.read_csv(O/'fixed_queries.csv')
assert len(fixed)==2720 and (fixed.cap==fixed.used).all()
assert ((fixed.FP+fixed.FN-2*fixed.cancel)==fixed.count_error).all()
stop=pd.read_csv(O/'stop_queries.csv')
assert len(stop)==3600
df=pd.concat([fixed[~fixed.policy.isin(['A2','A2M'])].assign(mode='fixed',wrong=0,worse=0,budget=1,sufficient=0,low_gain=0,success=0),stop])
per,res=calc(df)
put(per,'per_video_results')
put(res[res['mode']=='fixed'],'policy_comparison')
put(res[res.policy.isin(['A2','A2M'])],'ablation_results')
put(res[res['mode']!='fixed'],'stop_analysis')
g=res[res['mode']=='fixed']
print(g.query("task=='location'")[['policy','cap','F1_10','F1_30','F1_50']].round(4).to_string(index=False))
print(g.query("task=='count'")[['policy','cap','count_error','RMSE','cancel','any_cancel','exact_cancel']].round(3).to_string(index=False))
fig,axs=plt.subplots(1,3,figsize=(14,4.8))
for ax,task,y,label in zip(axs,['location','count','existence'],['F1_10','count_error','coverage'],['Scene F1 @ 0.1','Count MAE','Answer coverage']):
 for (p,m),z in res[res.task==task].groupby(['policy','mode']):
  if p=='P8':ax.axhline(z[y].iloc[0],ls=':',color='grey',label='Full scan (120)');continue
  if m!='fixed' and (p,m) not in [('A2','original'),('A2M','joint')]:continue
  ax.plot(z.used,z[y],marker='o',lw=2 if p.startswith('A') else 1,ls='-' if m=='fixed' else '--',label=p+' '+m)
 ax.grid(alpha=.22);ax.set_xlabel('Mean observed windows');ax.set_title(label)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False)
fig.tight_layout(rect=(0,.15,1,1));fig.savefig(O/'cost_curves.png',dpi=170)

