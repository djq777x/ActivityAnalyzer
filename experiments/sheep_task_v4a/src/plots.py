from reference import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#B6C6CA','text.color':'#162F43','axes.titleweight':'bold','savefig.dpi':170,'font.size':10})
colors=['#4078AA','#A67839','#55705E','#47366A','#008483','#D85337','#9985C3']
figs=Path('figures');figs.mkdir(exist_ok=True)
ms=cfg['methods']
def finish(fig,name):
 fig.savefig(figs/(name+'.png'),bbox_inches='tight',facecolor='white');plt.close(fig)
def main():
 d=pd.read_csv('summary/comparison.csv')
 g=d[d.b==20].set_index('m').loc[ms]
 fig,aa=plt.subplots(2,2,figsize=(11,6.3),layout='constrained')
 for ax,col,label in zip(aa.flat,['A','B','C','peak'],['A   有无判断 · 全题正确率 (%)','B   检索 · 阳性题成功率 (%)','C   占用时间 · 已答 MAE (百分点，越低越好)','D   明显峰 · 命中率 (%)']):
  v=g[col]*(1 if col=='C' else 100)
  bars=ax.bar(ms,v,color=colors,width=.72);ax.bar_label(bars,fmt='%.1f',padding=3)
  ax.set_ylim(0,v.max()*1.22);ax.set_title(label,loc='left',pad=11)
 fig.suptitle('20% 观察预算    |    六机位等权，三种子先配对平均',fontsize=15)
 finish(fig,'matrix')
 for keys,name in [([('B','阳性检索成功率'),('C','占用 MAE / 百分点'),('peak','明显峰命中率'),('cover','占用估计回答率')],'budget'),([('frames','检测帧数'),('calls','行为分类调用数'),('seconds','去重观察秒数'),('cap','首次命中成本 / 窗，失败按上限')],'cost')]:
  fig,axes=plt.subplots(2,2,figsize=(11,6.4));fig.subplots_adjust(top=.85,hspace=.45,wspace=.28)
  for ax,(col,label) in zip(axes.flat,keys):
   for m,c in zip(ms,colors):
    a=d[d.m==m].sort_values('b')
    ax.plot(a.b,a[col],'.-',color=c,label=m,lw=1.8,ms=9)
   ax.set_xticks([10,20,40],['10%','20%','40%']);ax.set_title(label,loc='left')
   ax.grid(axis='y',alpha=.2)
   if col in ['B','peak','cover']:ax.yaxis.set_major_formatter(PercentFormatter(1,0))
  fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=7,loc='upper center',frameon=False)
  finish(fig,name)
 f=pd.read_csv('summary/cumulative.csv')
 fig,axes=plt.subplots(1,3,figsize=(12,3.7),sharey=True);fig.subplots_adjust(top=.76)
 for ax,b in zip(axes,[10,20,40]):
  for m,c in zip(ms,colors):
   g=f[(f.m==m)&(f.b==b)]
   ax.step(g.n,g.found,where='post',label=m,color=c,lw=1.6)
  ax.set_title(str(b)+'% 观察预算',loc='left');ax.set_xlabel('累计观察窗口数');ax.set_ylim(0,1);ax.yaxis.set_major_formatter(PercentFormatter(1))
 axes[0].set_ylabel('曾返回有效片段的阳性题比例')
 fig.legend(*axes[0].get_legend_handles_labels(),ncol=7,loc='upper center',frameon=False);finish(fig,'first')
 paths=read('paths20')
 fig,axes=plt.subplots(2,1,figsize=(12,6),layout='constrained')
 for ax,uid,title in zip(axes,['Q47','Q06'],['行走 · 检索与占用偏好相反','站立 · 检索与占用偏好一致']):
  for i,(m,c) in enumerate(zip(ms,colors)):
   for n,r in enumerate(paths[uid,42,m]):
    ax.broken_barh([(r['i']*5,5)],(i-.35,.7),facecolors=c if n>=12 or i<3 else '#ABB6C0')
  ax.set_yticks(range(7),ms);ax.set_xlim(0,600);ax.set_xticks(range(0,601,120));ax.grid(axis='x',alpha=.4)
  ax.set_title(title+'    |    20% · 种子 42 · 灰色为共同起点',loc='left')
  ax.set_xlabel('相对时间 / 秒')
 finish(fig,'timeline')
if __name__=='__main__':main()
