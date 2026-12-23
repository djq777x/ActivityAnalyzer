"""Regenerate figures from tabulated outputs."""
from pathlib import Path
import ast
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent
F=H/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
 'axes.grid':True,'axes.axisbelow':True,'grid.alpha':.2,'pdf.fonttype':42,
 'axes.prop_cycle':matplotlib.cycler(color=['#2a5089','#da623b','#339079','#855b91','#746c56'])})
def save(fig,name):
 fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(F/(name+'.'+ext),dpi=320,bbox_inches='tight')
 plt.close(fig)
def read(n):return pd.read_csv(H/(n+'.csv'))
def offline():
 g=read('ratio_ablation');fig,axs=plt.subplots(1,3,figsize=(12.7,3.65))
 for method in ['Uniform','TES-V2','TES-noSub','Motion','CLIP']:
  z=g[g.method==method]
  for ax,m,title in zip(axs[:2],['recall','short_recall'],['All events (233)','Short events (20)']):
   ax.plot(z.k/1.2,z[m],marker='o',label=method)
   ax.set(title=title,xlabel='Window budget (%)',ylabel='Event coverage',xticks=[10,20,40],ylim=(-.05,1.02))
 for name in ['sub','top','random']:
  x=g[(g.k==24)&g.method.str.startswith(name+'_')&~g.method.str.contains('dynamic')].groupby('method').hit.mean()
  axs[2].plot([float(i.split('_')[1])*100 for i in x.index]+[100],x.tolist()+[g[(g.k==24)&(g.method=='Uniform')].hit.item()],marker='.',label=name)
 axs[2].set(xlabel='Uniform allocation (%)',ylabel='Events hit',title='Allocation at 20% budget')
 axs[0].legend(fontsize=7);axs[2].legend(fontsize=8);save(fig,'sampling')
 z=read('stop_ablation')
 z=z[(z.scope=='all')&(z.tol==.03)&(z.variant=='A2')&z.tes&(z.init=='TES')]
 fig,axs=plt.subplots(1,3,figsize=(12.6,3.6))
 for ax,task,m in zip(axs,['existence','count','location'],['accuracy','mae','tp_f']):
  for r in ['S0','S2','S7','guard']:
   f=z[(z.task==task)&(z.rule==r)]
   ax.plot(f.windows,f[m],marker='o',label=r)
  ax.set(xlabel='Mean windows observed',ylabel=dict(accuracy='Accuracy',mae='Count MAE',tp_f='Micro F1@0.1')[m],title=task.capitalize())
 axs[0].legend(fontsize=8);save(fig,'stopping')
 p=pd.read_csv(H/'decision_trace.csv.gz')
 p=p[(p.video=='D02_20260910185824')&(p.target=='eating')&(p.k==24)&(p.seed==42)]
 fig,axs=plt.subplots(2,3,figsize=(12.6,5.6),height_ratios=[1,2])
 for col,q in enumerate(['existence','count','location']):
  h=p[p.task==q].sort_values('step');n=int(h.before_stop.sum())
  ax=axs[0,col];ax.set(yticks=[],xlim=(0,600),title=q.capitalize()+' / '+str(12+n)+' windows',xlabel='Video time (s)')
  for group,color in [(ast.literal_eval(h.iloc[0].observed),'#2a5089'),(h[h.before_stop].action,'#da623b')]:
   for i in group:ax.axvspan(i*5,i*5+5,color=color)
  ax=axs[1,col];ax.axvspan(n,12,alpha=.12,color='gray')
  for m in ['R','trueR','I','G']:ax.plot(h.step,h[m],marker='.',label=m)
  ax.axvline(n,ls='--',color='black',lw=.8);ax.set(xlim=(-.2,12.2),xlabel='Decision index',ylabel='Loss or gain')
 axs[1,0].legend(fontsize=8)
 fig.suptitle('D02 / eating   |   blue: initial    orange: added    shaded: fixed-budget continuation')
 save(fig,'trajectory')
 h=pd.concat([pd.read_csv(f) for f in H.glob('train_D*.csv')])
 fig,axs=plt.subplots(1,4,figsize=(12,3.1))
 for ax,(name,d) in zip(axs,h.groupby('variant')):
  for _,u in d.groupby(['test','seed']):
   ax.plot(u.epoch,u.train,color='#2a5089',alpha=.25);ax.plot(u.epoch,u.validation,color='#da623b',alpha=.25)
  ax.set(title=name,xlabel='Epoch',ylabel='Huber loss',yscale='log')
 fig.suptitle('Six folds, three seeds   |   blue: training    orange: validation')
 save(fig,'training')
def online():
 x=read('online_timing')
 for k,y in x.groupby('k'):
  good=y.groupby(['video','target','task']).filter(lambda u:u.method.nunique()==5)
  if good.empty:continue
  fig,axs=plt.subplots(1,2,figsize=(10,4))
  for m,g in good.groupby('method'):
   axs[0].scatter(g.wall.mean(),g.success.mean(),s=50,label=m)
  axs[0].set(xlabel='Mean wall time per query (s)',ylabel='Task success rate',ylim=(-.08,1.08),title='Matched queries')
  axs[0].legend(fontsize=7)
  good.groupby('method')[['load_s','cheap_s','seek_s','vision_wall_s']].mean().plot.barh(stacked=True,ax=axs[1])
  axs[1].set(xlabel='Mean time (s)',ylabel='',title='Measured stages');axs[1].legend(fontsize=7)
  save(fig,'online_'+str(k))
if __name__=='__main__':
 offline()
 if (H/'online_timing.csv').exists():online()
