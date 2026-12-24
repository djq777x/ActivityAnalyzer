from sim import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17})
F=P/'figures';F.mkdir(exist_ok=True)
def out(name):
 plt.tight_layout();plt.savefig(F/(name+'.png'),dpi=300);plt.savefig(F/(name+'.pdf'));plt.close()
def read(i,n):return pd.read_csv(folder(i)/(n+'.csv'))
def main():
 a=read(1,'timeline');examples=[('D02_20260910185824','eating','seams')]
 for kind,fn in [('short',lambda t,p:any(y-x<4 for x,y in t)),('repeated',lambda t,p:len(t)>8),('false positives',lambda t,p:not t and len(p)>3),('miss',lambda t,p:t and match(p,t)[0]==0),('success',lambda t,p:t and match(p,t)[1]>.9)]:
  for x in a[a.method=='E5'].itertuples():
   if fn(gt(x.video,x.target),ast.literal_eval(x.intervals)):
    examples.append((x.video,x.target,kind));break
 fig,axs=plt.subplots(len(examples),1,figsize=(10,2*len(examples)))
 case=[]
 for ax,(v,q,kind) in zip(axs,examples):
  for i,m in enumerate(['Reference','E0','E1','E3','E5']):
   r=gt(v,q) if i==0 else ast.literal_eval(a[(a.video==v)&(a.target==q)&(a.method==m)].intervals.item())
   ax.broken_barh([(s,t-s) for s,t in r],(i-.34,.68),facecolors=['#143d58','#b34b39','#207777','#a68232','#4d649a'][i])
   case.extend(dict(video=v,target=q,case=kind,method=m,start=x,end=y) for x,y in r)
  ax.set(xlim=(0,600),yticks=range(5),yticklabels=['Reference','E0','E1','E3','E5'],title=f'{v}  {q}  |  {kind}')
 axs[-1].set_xlabel('Video time (s)');pd.DataFrame(case).to_csv(P/'private'/'case_timeline.csv',index=False);out('local_cases')
 fig,ax=plt.subplots(2,2,figsize=(10,6))
 d=read(1,'summary').set_index('method').loc[['E0','E1','E2','E3','E4','E5']]
 d.mae.plot.bar(ax=ax[0,0],rot=0,color='#177874',ylabel='Full scan count MAE')
 w=read(2,'summary');w=w[(w.version=='E5')&(w.k<120)]
 w.pivot(index='k',columns='method',values='f30').plot(ax=ax[0,1],marker='o',ylabel='F1 @ 0.3',legend=False)
 ax[0,1].legend(fontsize=6,ncol=2)
 c=read(2,'chain');c=c[(c.version=='E5')&(c.method=='TES-V2')]
 s=c.groupby('k')[['hit','roi_rows','track','classification','matched']].mean();s.plot.bar(ax=ax[1,0],rot=0,ylabel='Fraction of GT events',xlabel='TES windows',ylim=(0,1.15));ax[1,0].legend(fontsize=6,ncol=3)
 a=read(4,'replay');a=a[a.task=='location'];a.groupby(['k','ideal','mode']).f30.mean().unstack([1,2]).plot(ax=ax[1,1],marker='o',ylabel='Location F1 @ 0.3');ax[1,1].legend(fontsize=7)
 out('reconstruction')
 fig,ax=plt.subplots(2,2,figsize=(10,6))
 g=read(3,'overall');g['rate']=g.positive/g.states;g['advantage']=g.best-g.rule
 for f,b in zip(['rate','advantage'],ax[0]):g.pivot(index='task',columns='pool',values=f).plot.bar(ax=b,rot=0,ylabel=f);b.legend(fontsize=6)
 x=pd.read_csv(folder(3)/'all_gains.csv.gz')
 for t in T:ax[1,0].hist(x[t],bins=50,histtype='step',label=t,log=True)
 ax[1,0].legend(fontsize=7);ax[1,0].set_xlabel('One-step gain')
 a=read(6,'training');a.groupby(['epoch','method']).val.mean().unstack().plot(ax=ax[1,1],ylabel='Validation loss');ax[1,1].legend(fontsize=6)
 out('action')
 fig,ax=plt.subplots(2,3,figsize=(11,6))
 d=pd.read_csv(folder(6)/'predictions.csv.gz')
 for k,b in zip('RIG',ax[0]):
  for m in ['N0','N5','N6']:
   z=d[d.method==m];b.scatter(z[k],z[k+'hat'],s=1,alpha=.15,label=m,rasterized=True)
  b.set(xlabel='True '+k,ylabel='Predicted '+k);b.legend(markerscale=4,fontsize=7)
 x=read(6,'prediction_metrics').set_index('method')
 for m,b in zip(['Gmae','rho','regret'],ax[1]):x[m].plot.bar(ax=b,ylabel=m,rot=0,color='#2a6c83')
 out('network')
 a=read(8,'summary');fig,ax=plt.subplots(2,2,figsize=(11,6.5))
 for m,z in a[~a.adaptive].groupby('mode'):
  for b,k in zip(ax.ravel()[:3],['count_mae','f30','all_correct']):b.plot(z.windows,z[k],'o-',label=m);b.set(xlabel='Mean windows',ylabel=k)
 ax[0,0].legend(fontsize=6,ncol=2)
 if (folder(8)/'live.csv').exists():
  l=read(8,'live');l['label']=l.video.str[:3]+' '+l['mode']
  l.set_index('label')[['init','seek_s','vision_wall_s','planning_overhead','scan','setup']].plot.barh(ax=ax[1,1],stacked=True,xlabel='Seconds');ax[1,1].legend(fontsize=6,ncol=2)
 out('cost')
if __name__=='__main__':main()
