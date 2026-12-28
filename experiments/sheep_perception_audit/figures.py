from base import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family':['Microsoft YaHei','SimHei','DejaVu Sans'],'font.size':11,'text.color':'#122f47','axes.edgecolor':'#c4d0d5','xtick.color':'#314f60','ytick.color':'#314f60','axes.spines.top':False,'axes.spines.right':False})
def load(s):
 a=pd.read_csv(S/('behavior_metrics_by_'+s+'.csv'))
 return a[(a.scope=='all')&(a.unit==1)]
def export(n):
 plt.savefig(S/(n+'.png'),dpi=180,bbox_inches='tight',facecolor='white');plt.close()
def mat(ax,z,lx,ly,fmt):
 ax.imshow(z,cmap=LinearSegmentedColormap.from_list('teal',['#eef6f7','#087374']),vmin=0,vmax=1 if fmt else z.max(),aspect='auto')
 for (i,j),v in np.ndenumerate(z):
  ax.text(j,i,('%.3f'%v if fmt else str(int(v))) if np.isfinite(v) else '—',ha='center',va='center',color='white' if v>.59*(1 if fmt else z.max()) else '#0c354c')
 ax.set_xticks(range(len(lx)),lx);ax.set_yticks(range(len(ly)),ly);ax.tick_params(length=0,pad=7)
a=load('class').set_index('q').loc[names];b=load('camera')
fig,axes=plt.subplots(2,2,figsize=(10,6.2));fig.subplots_adjust(hspace=.6,wspace=.35)
for ax,(q,x) in zip(axes.flat,a.iterrows()):
 z=np.array([[x.TN,x.FP,x.unknown_neg_in_scope],[x.FN-x.unknown_positive,x.TP,x.unknown_positive]])
 mat(ax,z,['预测无','预测有','无输出'],['标注无','标注有'],False);ax.set_title(cn[q],loc='left')
fig.suptitle('每类单独核对  |  1 秒场景标签，保留无输出列',x=.04,y=1.02,ha='left',fontsize=15)
fig.text(.035,-.025,'无输出的标注阳性计入漏检，标注阴性不计入真阴性。每个面板独立着色。')
export('behavior_confusion_matrix')
fig,ax=plt.subplots(figsize=(9.5,4.8));z=b.pivot(index='key',columns='q',values='F1')[names];z['macro']=b[b.q=='micro'].set_index('key').macro_f1
mat(ax,z.values,list(cn.values())+['宏平均'],z.index,True);ax.set_title('各机位的行为 F1  |  全部有效秒',loc='left',pad=18,fontsize=15)
export('behavior_f1_by_camera')
fig,ax=plt.subplots(figsize=(9.5,4.5))
for j,(lab,col,clr) in enumerate([('人工标注','gt_share','#214869'),('行为片段','pred_share','#0e9188')]):
 bars=ax.barh(np.arange(4)+j*.35,a[col]*100,height=.32,label=lab,color=clr);ax.bar_label(bars,fmt='%.1f%%',padding=5)
ax.set_yticks(np.arange(4)+.175,list(cn.values()));ax.invert_yaxis();ax.set_xlim(0,100);ax.legend(frameon=False,loc='lower right')
ax.set_title('各行为占有效秒的比例  |  同一秒可有多个行为',loc='left',pad=18,fontsize=15)
export('prediction_vs_annotation')
if (D/'d16_e5_locations.csv').exists():
 f=pd.read_csv(D/'d16_e5_locations.csv')
 fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True)
 for i,v in enumerate(['V14','V15']):
  for j,q in enumerate(['lying','standing']):
   ax=axes[i,j];g=f[(f.q==q)&(f.video==v)]
   for label,clr in zip(['other','board','text'],['#175379','#ca4f24','#9d52a7']):
    t=g[g.zone==label];ax.scatter(t.x,t.y,s=10,c=clr,alpha=.42,edgecolors='none')
   ax.set(xlim=(0,2560),ylim=(1440,0));ax.set_title(v+'   '+cn[q]+'   |   '+str(len(g))+' 个片段',loc='left')
   ax.grid(alpha=.15)
 fig.suptitle('D16 轨迹框中心分布  |  每个保留片段取一次中位数',x=.08,ha='left',fontsize=15)
 fig.text(.08,.03,'原画面像素坐标。橙色为左下斜板附近，紫色为水印附近。重叠点不能直接折算成时长。')
 export('d16_centers')
