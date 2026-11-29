"""可复现的完整时间轴曲线及状态地图。"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

STATE_COLORS={'high_activity':'#df493f','medium_activity':'#f1be49','low_activity':'#63a8b7','global_low_local_high':'#8c55bb','suspected_interference':'#e78938','insufficient_data':'#808080'}


def render_plots(df,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    paths={}
    fig,ax=plt.subplots(figsize=(15,4),layout='constrained')
    for column,label in [('global_norm','Global frame difference'),('local_norm','Local top-k'),('flow_norm','Optical flow'),('fusion_score','Global-local fusion')]:
        if column in df:
            ax.plot((df.start+df.end)/120,df[column],label=label,linewidth=.85,alpha=.85)
    ax.set(xlabel='Video time (minutes)',ylabel='Independently normalized activity',ylim=(-.03,1.05),title='Activity curves - heuristic motion scores, not behavior labels')
    ax.grid(alpha=.2)
    if len(ax.lines): ax.legend(loc='upper right',ncol=2)
    p=out/'activity_curves.png'; fig.savefig(p,dpi=150); plt.close(fig); paths['activity_curves']=str(p)
    fig,ax=plt.subplots(figsize=(15,2.8),layout='constrained')
    for state,color in STATE_COLORS.items():
        part=df.loc[df.state==state] if 'state' in df else df.iloc[:0]
        spans=[(float(r.start)/60,(float(r.end)-float(r.start))/60) for r in part.itertuples()]
        if spans: ax.broken_barh(spans,(0,1),facecolors=color,linewidth=0)
    ax.set(xlabel='Video time (minutes)',yticks=[],ylim=(0,1),title='Full-timeline activity map (including insufficient data)')
    if not df.empty: ax.set_xlim(float(df.start.min())/60,float(df.end.max())/60)
    ax.legend(handles=[Patch(color=c,label=s.replace('_',' ')) for s,c in STATE_COLORS.items()],loc='upper center',bbox_to_anchor=(.5,-.35),ncol=3,fontsize=8)
    p=out/'activity_map.png'; fig.savefig(p,dpi=150,bbox_inches='tight'); plt.close(fig); paths['activity_map']=str(p)
    return paths
