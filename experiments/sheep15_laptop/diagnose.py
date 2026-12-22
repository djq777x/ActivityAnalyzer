from choose import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def main():
 def read(s):return pd.read_csv(O/(s+'.csv'))
 e=read('event_coverage');p=read('plans');a=read('decisions')
 # Paired results excluding the whole recording with a verified decoder discontinuity.
 damaged=set(read('failed_windows').video)
 clean=e[~e.video.isin(damaged)]
 save('intact_videos_sensitivity',clean.groupby(['method','budget']).selected_hit.agg(['size','sum','mean']).reset_index())
 q=p.pivot(index=['budget','video','task'],columns='method',values='ids')
 r=[]
 for (b,v,t),row in q.iterrows():
  x,y=[set(map(int,row[m].split())) for m in ['TES-V2','TES-noSub']]
  r.append(dict(video=v,task=t,budget=b,only_full=' '.join(map(str,sorted(x-y))),only_ablation=' '.join(map(str,sorted(y-x))),changed=len(x-y)))
 save('swaps',r)
 fig,axes=plt.subplots(1,3,figsize=(13,4.8))
 colors=['#444F64','#BC682C','#8455A6','#327BB4','#5BA285','#006D64']
 z=read('sampling')
 for ax,metric,title in zip(axes,['ER','short_ER','duration_coverage'],['Any overlap · 233 events','Short events · 20 events','Fraction of event time']):
  for m,c in zip(methods,colors):
   g=z[z.method==m]
   ax.plot(g.budget*100,g[metric]*100,label=m,color=c,linewidth=2.6 if m=='TES-V2' else 1.55,marker='o' if m!='TES-noSub' else 's',linestyle='--' if m=='TES-noSub' else '-')
  ax.set(xticks=[10,20,40],xlabel='Window budget (%)',ylabel='Coverage (%)')
  ax.set_title(title,loc='left',fontweight='bold',fontsize=12)
  ax.grid(axis='y',alpha=.2);ax.spines[['right','top']].set_visible(False)
 fig.legend(*axes[0].get_legend_handles_labels(),ncol=6,loc='lower center',frameon=False)
 fig.tight_layout(rect=(0,.10,1,1));fig.savefig(O/'coverage.png',dpi=155);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9.6,4.4))
 rows=read('mounting').query("budget==0.2 and method=='TES-V2'").sort_values('video')
 for i,x in enumerate(rows.itertuples()):
  ax.barh(i,x.end-x.start,left=0,color='#DADFE7',height=.62)
  for j,m in enumerate(['TES-V2','Uniform']):
   s=a[(a.video==x.video)&(a.task=='mounting')&(a.budget==.2)&(a.method==m)]
   for z in s.itertuples():
    l=max(z.start,x.start);u=min(z.end,x.end)
    if l<u:ax.barh(i-.14+j*.28,u-l,left=l-x.start,color=['#007769','#AE631B'][j],height=.22)
  ax.text(x.end-x.start+.15,i,f'{x.selected_s:.3f} s TES',va='center',fontsize=9)
 ax.set_yticks(range(4),[x.video for x in rows.itertuples()])
 ax.invert_yaxis();ax.set_xlim(0,12.4);ax.set_xlabel('Seconds since annotated onset')
 ax.set_title('Mounting at 20%   /   TES-V2 (teal) and Uniform (orange)',loc='left',fontweight='bold')
 ax.spines[['right','top']].set_visible(False)
 fig.tight_layout();fig.savefig(O/'mounting.png',dpi=150);plt.close(fig)
 print(clean[clean.budget==.2].groupby('method').selected_hit.agg(['size','sum','mean']))
 print(read('sampling').query('budget==0.2')[['method','ER10','ER30','ER50','precision']])
if __name__=='__main__':main()
