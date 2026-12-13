"""Offline summaries and plots, never imported by the observation policy."""
from pathlib import Path
import sys,json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from action_value_search import truth

def build(out):
    def read(n):return pd.read_csv(out/(n+'.csv'))
    def save(n,d):d.to_csv(out/(n+'.csv'),index=False,encoding='utf-8-sig',float_format='%.10g')
    S,A,R,T,M,Q,B=[read(n) for n in ['states','action_value_labels','residual_error_labels','single_vs_multi_step','marginal_expansion_gain','policy_comparison','branch_rollout_results']]
    gt=truth()
    assert S.state_id.is_unique and set(S.state_id)==set(R.state_id)
    assert (A.groupby('state_id').size()==6).all()
    assert (Q.horizon==Q.added_windows).all() and Q.in_tree.all()
    assert not any(x in S for x in ['event_status','TP','FN','true_count','reward','current_loss'])
    for y in S.itertuples():
        seen=set(json.loads(y.observed))
        assert len(seen)+y.remaining==round(y.budget*120)
    for y in B.itertuples():
        ids=[int(x.split(':')[1]) for x in y.path.split('|')]
        assert len(set(ids))==y.depth and y.remaining>=0
    metrics=['F1_10','F1_30','F1_50','TP','FP','FN','count','gain','regret']
    per=Q.groupby(['task','root','budget','horizon','policy'],as_index=False)[metrics].mean()
    group=['task','budget','horizon','policy']
    r=per.groupby(group)[metrics].mean()
    r['roots']=per.groupby(group).size()
    save('oracle_regret_summary',r.reset_index())
    eq=per[per.horizon==3]
    loc=eq[eq.task=='location'];count=eq[eq.task=='count']
    ls=loc.groupby('policy')[metrics].mean()
    cs=count.groupby('policy')[metrics].mean()
    f=loc.pivot(index='root',columns='policy',values='F1_10')
    top=(f.P5-f.P3).idxmax()
    assert np.isclose((f.P5-f.P3).max(),f.loc[top,'P5']-f.loc[top,'P3'])
    feature_names=['remaining','observed_ratio','runs','candidates','expandable','edge_events','mean_duration','longest','walking_p','G_mean','C_mean','fusion_mean','fusion_sd','fusion_max']
    data=S.merge(R[['state_id','horizon','best_gain_at_h','current_loss']],on='state_id')
    corrs=[]
    for task,grouped in data[data.horizon==3].groupby('task'):
        for b,g in [('all',grouped),*grouped.groupby('budget')]:
            for target in ['best_gain_at_h','current_loss']:
                for key in feature_names:
                    rho=g[[key,target]].corr('spearman').iloc[0,1]
                    corrs.append(dict(task=task,budget=b,n=len(g),feature=key,target=target,rho=rho))
    save('feature_correlations',pd.DataFrame(corrs))
    groups=[]
    for task,g in T[T.depth>1].groupby('task'):
        for (b,d),part in g.groupby(['budget','depth']):
            x=A[(A.budget==b)&(A.task==task)&(A.horizon>=d)]
            groups.append(dict(task=task,budget=b,depth=d,n=len(part),disjoint=int(part.disjoint.sum()),rate=part.disjoint.mean(),
                negative_to_positive=((x.G1<0)&(x['G'+str(d)]>0)).sum(),actions=len(x)))
    dif=pd.DataFrame(groups)
    save('difference_summary',dif)
    # Use shared prefixes to avoid comparing different populations at each step.
    index=M.set_index(['root','path'])
    matched=[]
    for v in M[M.depth==3].itertuples():
        for i in range(1,4):
            path='|'.join(v.path.split('|')[:i])
            row=index.loc[(v.root,path)]
            matched.append(dict(root=v.root,full=v.path,depth=i,gain=row.immediate,region_s=row.continuous_s))
    matched=pd.DataFrame(matched)
    save('paired_expansions',matched)
    costs=[]
    for task,z in R.groupby('task'):
        for h in range(4):
            g=z[z.horizon==3]
            costs.append(dict(task=task,depth=h,seconds=h*5,loss=g.current_loss.mean()-(g['gain_vs_STOP_'+str(h)].mean() if h else 0)))
    save('stop_cost_curve',pd.DataFrame(costs))
    # Post-hoc event transitions, never supplied to branch construction.
    transitions=[]
    for y in Q[(Q.task=='location')&(Q.horizon==3)&(Q.policy!='P0')].itertuples():
        start=R[R.state_id==y.state_id].iloc[0]
        for j,(eid,a,b) in enumerate(gt):
            transitions.append(dict(root=y.root,budget=y.budget,policy=y.policy,path=y.path,event=f'E{j+1:02}',event_id=eid,
                start_s=a,end_s=b,before=start.event_status.split('|')[j],after=y.event_status.split('|')[j],
                initial_longest=json.loads(start.longest_s)[j],final_longest=json.loads(y.longest_s)[j]))
    tr=pd.DataFrame(transitions)
    save('event_transitions',tr)
    save('representative_cases',tr[tr.root.isin([top,'S109'])])
    fig=out/'figures';fig.mkdir(exist_ok=True)
    colors=['#677689','#2f6796','#cc7c32','#9962ad','#13968c','#bb3c5c']
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'font.size':10})
    def export(name):
        plt.tight_layout()
        plt.savefig(fig/(name+'.png'),dpi=170,bbox_inches='tight')
        plt.close()
    ca=A[(A.root==top)&(A.task=='location')].copy()
    ca.index=[a+' '+str(i) for a,i in zip(ca.action,ca.window_id)]
    ax=ca[['G1','G2','G3']].plot.bar(figsize=(9,4),color=colors[3:],rot=0)
    ax.set(title=f'{top}   /   Same first action, best continuation at each depth',ylabel='F1 gain')
    ax.axhline(0,color='#444',lw=.8);export('same_state')
    _,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,df,col,title in zip(axs,[ls,cs],['F1_10','count'],['Event F1   /   higher is better','Count MAE   /   lower is better']):
        bars=ax.bar(df.index,df[col],color=colors)
        ax.bar_label(bars,fmt='%.3f',fontsize=9);ax.set_title(title);ax.margins(y=.17)
    export('policies')
    _,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,task in zip(axs,['location','count']):
        g=A[(A.task==task)&(A.horizon==3)].groupby(['G1','G3']).size().reset_index(name='n')
        ax.scatter(g.G1,g.G3,s=9+g.n*3,alpha=.55,c=colors[1])
        ax.axhline(0,color='gray',lw=.8);ax.axvline(0,color='gray',lw=.8)
        ax.set(title=task+'   /   size reflects frequency',xlabel='Immediate gain',ylabel='Best 3-step gain')
    export('scatter')
    ax=dif[dif.task=='location'].pivot(index='budget',columns='depth',values='rate').rename(columns={2:'H1 vs H2',3:'H1 vs H3'}).plot.bar(figsize=(7,4),rot=0,color=colors[1:3])
    ax.set(xticklabels=['10%','20%','40%'],ylabel='Disjoint optimal sets (fraction)',xlabel='Budget cap',title='Location   /   eligible states per horizon')
    export('differences')
    _,ax=plt.subplots(figsize=(8,4))
    for j,(label,d,col) in enumerate([('3-step chains',matched,'gain'),('All prefixes',M,'immediate')]):
        g=d.groupby('depth')[col].mean()
        ax.plot(g.index,g.values,marker='o',label=label,color=colors[j+1])
    ax.set(xticks=[1,2,3],xlabel='Adjacent expansion number',ylabel='Mean incremental F1',title='Repeated expansion within one connected region')
    ax.grid(alpha=.2);ax.legend(frameon=False);export('marginal')
    _,ax=plt.subplots(figsize=(9,4))
    for j,m in enumerate(['P1','P2','P3','P4']):
        g=np.sort(f.P5-f[m])
        ax.step(g,np.arange(1,len(g)+1)/len(g),label='P5 minus '+m,color=colors[j+1])
    ax.set(xlabel='F1 gap',ylabel='Cumulative fraction',title='Three new windows   /   finite-tree oracle gaps')
    ax.legend(frameon=False);export('regret')
    _,axs=plt.subplots(1,2,figsize=(11,4))
    for ax,g,col,title in zip(axs,[loc,count],['F1_10','count'],['Location F1','Count MAE']):
        z=g.pivot_table(index='budget',columns='policy',values=col)
        z.plot.bar(ax=ax,color=colors,rot=0,legend=False,width=.82)
        ax.set(xticklabels=['10%','20%','40%'],xlabel='Budget cap',title=title)
    axs[1].legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False);export('budgets')
    _,axs=plt.subplots(2,1,figsize=(12,6),sharex=True)
    for ax,root in zip(axs,[top,'S109']):
        initial=json.loads(S[S.root==root].iloc[0].observed)
        for a,(_,l,r) in enumerate(gt):
            ax.axvspan(l,r,color='#dbe3eb',alpha=.65)
            ax.text((l+r)/2,3.65,str(a+1),ha='center',fontsize=8)
        for j,m in enumerate(['P1','P3','P5']):
            row=Q[(Q.root==root)&(Q.task=='location')&(Q.policy==m)].iloc[0]
            ax.barh(j,np.full(len(initial),5),left=np.array(initial)*5,height=.5,color='#8a939c')
            for a,move in enumerate(row.path.split('|')):
                i=int(move.split(':')[1]);ax.barh(j,5,left=i*5,height=.65,color=colors[a+1])
                ax.text(i*5+2.5,j+.36,str(a+1),fontsize=8,ha='center')
        ax.set(xlim=(0,600),ylim=(-.6,4.2),yticks=[0,1,2],yticklabels=['P1','P3','P5'],ylabel=root)
    axs[0].legend(handles=[Patch(color=c,label=l) for c,l in zip(['#dbe3eb','#8a939c']+colors[1:4],['Walking GT','Seed state','Step 1','Step 2','Step 3'])],ncol=5,loc='lower left',bbox_to_anchor=(0,1),frameon=False)
    axs[1].set_xlabel('Video time (s)');export('timeline')
    def table(df):
        return '| '+' | '.join(map(str,df.columns))+' |\n|'+'---|'*len(df.columns)+'\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in df.round(5).itertuples(index=False,name=None))
    print('Largest F1 difference',top)
    print(tr[(tr.policy=='P5')].groupby(['before','after']).size())
    print(pd.DataFrame(costs))
    report=f"""# TEG-PlanNet V1 · 同状态分支回放

**建议先研究任务条件化的剩余风险预测与自适应动作选择。** 定位中存在值得研究的延迟收益，但还不足以决定训练三步价值网络。计数的证据更弱。以下结果仅来自 D01_20260913072532 前 600 秒，所有状态共享同一视频与 13 个 Walking 真值。

## 实验单位与限制

216 条来源记录去重得到 186 个观察状态，计数与定位分别建表，共 372 个任务状态。10%、20%、40% 是最大窗口预算，分别有 30、78、78 个观察状态。186 个允许追加一步，141 个允许两步，96 个允许三步。每步 6 个候选，按更新后的状态继续生成，完整回放 26,928 条路径前缀。两任务共享相同的物理观察树，STOP 单列。状态之间共享窗口、前缀与真值，不能当成独立视频。

P0 为五个随机种子的均值，P1 为 V0 规则，P2 为从当前状态预排的固定邻域。P3、P4、P5 分别用真值滚动搜索 1、2、3 步，每次执行第一步，按剩余步数截断。三者均为**不可部署的离线诊断**。P5 在三窗任务中穷举，理论上不可能劣于同树策略，重点是差距大小。未调用新模型，Full Scan 的跟踪与行为状态可能含其他窗口信息。

## 1 · 动作差异和延迟收益

186 个状态的候选单步定位收益极差均大于零，均值 0.05196、中位 0.05526；计数绝对误差改善的极差均值 1.258 次。最优首动作集合在容差 1e−10 内无交集才算不一致。

|任务|单步与两步|单步与三步|三步可用候选中即时负、累计正|
|---|---:|---:|---:|
|定位|35/141（24.82%）|15/96（15.63%）|192/576（33.33%）|
|计数|0/141|0/96|26/576（4.51%）|

同一批 96 个状态中，定位单步与两步不一致为 23/96。只在不一致状态中比较，允许后续均最优时，解除贪心首步限制使两步和三步分别多获 0.03855、0.02368 F1。负转正比例的分母是该深度全部候选，包含后续其他动作带来的收益，不能把累计改善全归给第一步。

{table(dif[dif.task=='location'])}

10% 上限仅有 12 个可追加三步的状态，没有发现三步首动作冲突。20% 和 40% 分别有 11/42 和 4/42。差异随预算和状态组成变化。

![同状态](figures/same_state.png)
![不一致](figures/differences.png)
![延迟收益](figures/scatter.png)

## 2 · 等成本策略对照

仅使用可追加三步的 96 个状态，分预算为 12、42、42 个，每个状态增加 15 秒观察。结果为逐状态等权均值，不是将所有策略跑满 40% 的视频级 F1。敏感性列对主阈值所选路径重新计分，不按新阈值重新择优。

### 时间定位

{table(ls.reset_index())}

P5 相比 P1、P2、P3、P4 平均 F1 分别高 0.06748、0.06569、0.02223、0.00779。P5 对 P3 在 46 个状态改善，50 个持平。在 tIoU 0.50 下 P5 未超过 P3。按最大预算分组的主阈值 F1 如下。

{table(loc.pivot_table(index='budget',columns='policy',values='F1_10').reset_index())}

### 场景计数

{table(cs.reset_index())}

count 为绝对计数误差，越小越好。P5 对 P1 少 1.35417 次，对 P3 仅少 0.0625 次。最优首动作集合始终相交，不代表按固定顺序打破平局的贪心过程一定选中多步最优路径。10% 上限 P3、P4、P5 的 MAE 均为 2.6667。计数与定位单独择优，预测次数相等也可能同时有 FP、FN。两表 gain 为从根出发的误差减少量，regret 为相对相同步数有限树最佳结果的差距，单位分别为 F1 和事件次。

![策略](figures/policies.png)
![差距](figures/regret.png)
![分预算](figures/budgets.png)

## 3 · 同一区域的边际收益与预算取舍

要求下一步扩展接在前一步更新后的同一连续段。对可完整执行三次的 192 条链逐步配对，三个位置平均即时 ΔF1 为 0.01676、0.00085、0.00132；零收益分别 124、158、151 次，负收益分别 23、18、17 次。后两步平均低于首步，但第三步略有回升，未呈严格单调递减。配对链共享前缀，全部前缀另列 marginal_expansion_gain.csv。

![边际](figures/marginal.png)

- S062 是 P5 与 P3 终局 F1 差距最大的事后案例。P3 连扩 74、75、76，E09 原先已匹配，最终仍 3 TP、5 FP。P5 先探索 95（即时 −0.01299），再扩展 94、探索 30，恢复 E11 与 E07，达到 5 TP、5 FP。F1 从 0.28571 变为 0.43478。这里有具体的机会成本，不能据此推断所有连续扩展都浪费预算。
- S109 中 P1、P2 和三个参考均选 109、69、97，E09 的最长连续观察从 5 秒延至 10 秒并恢复匹配。此例用规则即可获益。时间轴数字为事件序号和动作步序，细节见 representative_cases.csv。

![案例时间轴](figures/timeline.png)

## 4 · 哪些误差能在有限步内改善

{table(pd.DataFrame(costs))}

深度零为 STOP。每步增加 5 秒观察，表中为相应固定深度可获得的最低平均损失，不代表工具墙钟时间。相同 96 个状态的定位误差从 0.62151 降至 0.52117，计数 MAE 从 6.90625 降至 5.52083。全量 186 个状态中，允许 STOP 且至多追加三窗时，平均可改善 0.07460 F1 或 1.04839 次计数误差。剩余部分不能直接称为不可修复。

三步定位参考使 557 次未覆盖状态－事件组合中的 74 次转为 TP，118 次低重叠中 78 次转为 TP，1 次竞争也恢复。仍有 482 次未覆盖、40 次重叠不足、1 次竞争。没有已覆盖但完全无重叠预测的 FN。低重叠可能同时涉及证据长度和预测边界，场景级记录无法证明个体分类错误；FP 仍须结合人工复核判断。

## 5 · 可观测特征与研究选择

在可追加三步的 96 个状态中，定位最优累计收益与当前候选事件数、观察比例、连续段数量的 Spearman ρ 分别为 −0.595、−0.592、−0.546，与未观测融合分均值和剩余预算分别为 +0.561、+0.323。已观测 Walking 概率均值仅 +0.115。按预算分组后，计数收益与候选数在 20% 为 −0.773、40% 为 +0.596，方向反转。完整分层相关见 feature_correlations.csv。预算、采样轨迹和状态成熟度存在混杂，不能仅凭相关性证明可学习性。

建议下一阶段先评估任务条件化剩余误差、有限步可改善量与动作排序，保留规则、固定邻域、一步与两步参考。只有在留出视频上稳定观察到额外延迟收益并覆盖决策成本后，再投入多步网络。应补充不同机位、日期、光照、遮挡、羊群密度、长短事件、事件密集与无目标负样本，包含高相似非目标动作与真实跟踪断裂。按源视频和机位划分，避免相邻窗泄漏，收集同状态多分支真实稀疏推理、跟踪重置、执行成本和人工复核边界。当前未开展存在性查询、训练或泛化检验。

[复现和数据字典](implementation_audit.md)
"""
    (out/'branch_value_report.md').write_text(report,encoding='utf8')

if __name__=='__main__':build(Path(sys.argv[1]))
