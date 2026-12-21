from stop import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
dest=root if tag=='subject' else root/'video_only'
dest.mkdir(exist_ok=True)
for f in out.glob('*.csv'):
 if f.name[0].isdigit():continue
 (dest/f.name).write_bytes(f.read_bytes())
def readcsv(n):return pd.read_csv(dest/(n+'.csv'))
th=readcsv('threshold_search')
idx=['mode','weight','scope','rule']
ch=[]
for key,y in th.groupby(idx):
 for tol in ['0.01','0.03','0.05']:
  u=y[y[tol]==1]
  ch.append(dict(**dict(zip(idx,key)),tol=tol,feasible=len(u)==1,setting='none' if u.empty else str(u.iloc[0][list('RIGNPC')].dropna().to_dict())))
pd.DataFrame(ch).to_csv(dest/'threshold_choices.csv',index=False)
z=pd.read_pickle(out/'stops')
z=z[(z.tol==.03)&(z.scope=='shared')&(z['mode']=='normal')]
s=z.pivot(index=['video','seed','target','task','budget','weight'],columns='rule',values='used')
print(tag,'different S5/7',s[s.index.get_level_values('weight')==0].eval('S5!=S7').sum(),'no solution',sum(not c['feasible'] for c in ch))
print(z.query("rule=='S7' and weight==0 and wrong and fixable")[['video','target','task','budget','seed','used','maxK']].head(1))
if tag!='subject':sys.exit()
figdir=root/'figures';figdir.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'pdf.fonttype':42,'axes.prop_cycle':matplotlib.cycler(color=['#12658a','#dd6738','#28a183','#9467bd'])})
def finish(name):
 plt.tight_layout()
 for ext in ['png','pdf']:plt.savefig(figdir/(name+'.'+ext),dpi=320,bbox_inches='tight')
 plt.close()
d=pd.read_pickle(out/'scores').query("part=='test' and track=='common' and model in ['A2','rank']")
for m in ['R','I','calibration']:
 fig,axes=plt.subplots(1,3,figsize=(11,3.4))
 for ax,q in zip(axes,tasks):
  for name,g in d[d.task==q].groupby('model'):
   if m=='calibration':
    p=g.groupby(np.digitize(g.r,[.05,.1,.2,.4,.6,.8,1.000001]))[['r','R']].mean()
    ax.plot(p.r,p.R,'o-',label=name)
   else:ax.scatter(g[m],g[m.lower()],s=7,alpha=.24,label=name,rasterized=True)
  ax.plot([0,1],[0,1],'k--',lw=.7);ax.set(title=q.capitalize(),xlabel='Mean score' if m=='calibration' else 'True '+m,ylabel='Observed risk' if m=='calibration' else 'Predicted '+m)
 axes[0].legend();finish(m)
cal=readcsv('risk_calibration').query("task=='existence' and track=='common' and model=='A2' and method!='raw'")
plt.figure(figsize=(5,4))
for name,g in cal.groupby('method'):
 p=g.groupby('bin')[['score','actual']].mean();plt.plot(p.score,p.actual,'o-',label=name)
plt.plot([0,1],[0,1],'k--');plt.legend();plt.xlabel('Error probability');plt.ylabel('Observed error');finish('reliability')
a=readcsv('stop_policy_comparison').query("mode=='normal' and weight==0 and scopeQ=='all' and scope=='shared' and rule!='positive'")
b=a[a.tol==.03];c=b.groupby('rule').mean(numeric_only=True)
c[['tsr','reported']].plot.bar(figsize=(7,3.5),rot=0,ylabel='Success rate');plt.legend(['Offline','Answered and correct']);finish('success')
c[['safe','limited','budget_end']].plot.bar(stacked=True,rot=0,figsize=(8,4),ylabel='Stop fraction');plt.legend(['Provisional','Insufficient','Budget'],loc='upper center',ncol=3,bbox_to_anchor=(.5,1.18));finish('reason')
b[b.rule.isin(['S0','S2','S4','S7'])].pivot_table(index='task',columns='rule',values='frac').plot.bar(rot=0,ylabel='Observed fraction');finish('cost')
plt.figure(figsize=(6,4))
for n,g in a[a.rule.isin(['S2','S3','S4','S7'])].groupby('rule'):
 h=g.groupby('tol').mean(numeric_only=True);plt.plot(h.frac,h.tsr,'o-',label=n)
plt.legend();plt.xlabel('Observed fraction');plt.ylabel('Offline success');finish('tradeoff')
f=th.query("mode=='normal' and weight==0 and rule=='S2' and scope=='unified'")
plt.figure(figsize=(5,3));plt.plot(f.R,f.loss,'o-',label='Loss');plt.plot(f.R,f.cost,'o-',label='Cost');plt.legend();plt.xlabel('Risk threshold on validation');finish('threshold')
p=readcsv('decision_trajectories').query("weight==0 and seed==42 and budget==40")
v=p.groupby(['video','target']).size().idxmax()
p=p[(p.video==v[0])&(p.target==v[1])]
for name in ['trace','signals']:
 fig,axes=plt.subplots(1,3,figsize=(11,3.4))
 for ax,q in zip(axes,tasks):
  h=p[p.task==q];ax.set(title=q,xlabel='Decision round')
  if name=='trace':
   for act,g in h.groupby('action'):ax.scatter(g.step+1,5*g.window,label=act)
   ax.set_ylabel('Window start (s)')
  else:
   for col in ['R','I','G','loss']:ax.plot(h.step+1,h[col],label=col)
  ax.legend(fontsize=8)
 fig.suptitle(' / '.join(v));finish(name)
