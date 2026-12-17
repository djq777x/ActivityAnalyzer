import pandas as pd,numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parent
d=pd.read_csv(O/'policy_comparison.csv')
d=d[d.policy.isin(['H'+str(j) for j in range(8)])]
fig,axes=plt.subplots(2,2,figsize=(13,8))
for ax,y,title in zip(axes.flat,['F10','MAE','used','plan_ms'],['Scene localization F1 @ 0.10','Count MAE (events)','Windows observed','Iterative planning time (ms, symlog)']):
 for i,(k,g) in enumerate(d.groupby('budget')):
  ax.bar(g.policy.map(lambda p:int(p[1]))+(.22*(i-1) if k!=120 else 0),g[y],width=.21,label=str(k)+' windows',color=['#57b3ab','#2862a5','#ef9546','#525967'][i])
 ax.set_xticks(range(8),['H'+str(j) for j in range(8)])
 ax.set_title(title,loc='left')
 ax.grid(axis='y',alpha=.2);ax.spines[['right','top']].set_visible(False)
 if y=='plan_ms':ax.set_yscale('symlog',linthresh=.01)
axes[0,0].legend(ncol=4,loc='upper left',bbox_to_anchor=(0,1.32),frameon=False)
fig.suptitle('Walking  /  7 development videos  /  held-out folds, seed 42',x=.055,ha='left',weight='bold')
fig.tight_layout(rect=(0,0,1,.93));fig.savefig(O/'comparison.png',dpi=160)
t=pd.read_csv(O/'decision_trace.csv')
g=t[(t.video.str.startswith('D01'))&(t.task=='count')&(t.budget==12)&(t.policy=='H6')]
g[['step','remaining','events','pool','rank','G','R','I','action','window','reason','plan_ms']].to_csv(O/'example_trace.csv',index=False,encoding='utf-8-sig')

