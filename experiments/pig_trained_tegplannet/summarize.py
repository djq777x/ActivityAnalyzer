from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
p=Path(__file__).resolve().parent
def load(f):return pd.read_csv(p/(f+'.csv'),dtype={'video':str})
def plot():
    df=load('formal')
    fig,ax=plt.subplots(1,3,figsize=(12,3.6))
    for a,k in zip(ax,['box_loss','cls_loss','dfl_loss']):
        for g in ['train','val']:a.plot(df.epoch,df[g+'/'+k],label=g)
        a.set(xlabel='Epoch',ylabel=k);a.legend()
    fig.tight_layout();fig.savefig(p/'loss.png',dpi=150)
    for split in ['val','test']:
        c=load(split+'/confusion_counts').pivot(index='ground',columns='predicted',values='count').fillna(0)
        fig,a=plt.subplots(figsize=(8,6))
        im=a.imshow(c.div(c.sum(axis=1),axis=0),vmin=0,vmax=1,cmap='Blues',aspect='auto')
        a.set_xticks(range(len(c.columns)),c.columns,rotation=60,ha='right')
        a.set_yticks(range(len(c)),c.index)
        a.set(xlabel='Predicted',ylabel='Official',title=split+' | normalized by reference')
        fig.colorbar(im);fig.tight_layout();fig.savefig(p/split/'confusion.png',dpi=135)
    df=load('policies')
    rows=[]
    for a in df.itertuples():
        for b in df[df.strict>=a.strict-1e-10].itertuples():
            if a.policy=='B4' and b.policy!='B4':
                rows.append(dict(budget=a.budget,target=a.strict,candidate=b.policy,cap=b.budget,strict=b.strict,observed=b.observed,delta_vs_B4=b.observed-a.observed))
    pd.DataFrame(rows).to_csv(p/'matched_quality.csv',index=False)
    fig,ax=plt.subplots(1,3,figsize=(13,4))
    for g,y in df.groupby('policy'):
        for a,m in zip(ax,['strict','count_mae','loc30']):
            a.plot(y.observed*100,y[m],'.-',label=g)
            a.set(xlabel='Observed time (%)',ylabel=m)
    ax[2].legend(fontsize=7);fig.tight_layout();fig.savefig(p/'cost.png',dpi=150)
    q=load('queries');d=load('decisions')
    s=q.groupby(['video','label','task','start','budget']).windows.nunique()
    z=q.pivot(index=['video','label','task','start','budget'],columns='policy',values='windows').dropna(subset=['B1'])
    print('same',sum(z.B1==z.B2),len(z))
    out=[]
    for (b,m),x in q.groupby(['budget','policy']):
        stop=x[x.early]
        a=d[(d.budget==b)&(d.policy==m)]
        out.append(dict(budget=b,policy=m,queries=len(x),early=len(stop),wrong=int(stop.wrong_stop.sum()),lost=int(stop.lost_success.sum()),decisions=len(a),states_over3=(a.outside3>0).sum(),median_count_z3=a.outside3.median(),max_z=a.max_abs_z.max()))
    pd.DataFrame(out).to_csv(p/'stopping.csv',index=False)
    q[(~q.correct)&(q.policy.isin(['B0','B4','B4_RIG']))].to_csv(p/'failures.csv',index=False)
    v=load('by_video')
    v.groupby(['budget','policy'])[['strict','count_mae','loc30','observed']].agg(['mean','min','max']).to_csv(p/'video_range.csv')
if __name__=='__main__':plot()
