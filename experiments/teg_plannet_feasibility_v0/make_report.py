"""Render frozen offline results without invoking the planner."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

def render(out):
    def read(name):return pd.read_csv(out/(name+'.csv'))
    s=read('evaluation_summary');e=read('event_evidence_completeness')
    t=read('offline_evaluation_trace');w=read('selected_windows');p=read('predicted_events')
    main=s[(s.tiou==.1)&(s.budget>=.4)].set_index('method')
    focus=e[e.budget>=.4]
    colors=['#556581','#cb6d29','#326fab','#8265a6','#008477','#b33659','#44484b']
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'font.size':10})
    def export(name):
        plt.tight_layout()
        plt.savefig(out/'figures'/(name+'.png'),dpi=180,bbox_inches='tight')
        plt.close()
    def grouped(df,title,name,unit):
        ax=df.plot.bar(figsize=(10,4),rot=0,color=colors[:len(df.columns)],width=.8)
        ax.grid(axis='y',alpha=.22);ax.set(title=title,xlabel='',ylabel=unit)
        ax.legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False)
        export(name)
    grouped(main[['Precision','Recall','F1']],'Walking at 40% budget   /   P6 full reference','metrics','Score')
    fig,ax=plt.subplots(figsize=(9,4))
    for m in ['P3','P4','P5']:
        d=t[(t.method==m)&(t.budget==.4)&(t.step_id>=24)]
        ax.plot(d.step_id,d.F1_after,'o-',ms=4,label=m,color=colors[int(m[-1])])
    ax.set(xlabel='Observed windows (24 shared seed + 24 additions)',ylabel='F1',title='Post-hoc trajectory at 40%   /   fixed batches replayed in commitment order')
    ax.grid(alpha=.2);ax.legend(frameon=False);export('trajectory')
    a=t[(t.method=='P5')&t.action_type.isin(['Explore','Expand'])].copy()
    a['round']=a.step_id-(a.budget*60).astype(int)
    fig,ax=plt.subplots(figsize=(11,3))
    for i,b in enumerate([.1,.2,.4]):
        for r in a[a.budget==b].itertuples(index=False):
            j=int(r.step_id-b*60)
            ax.barh(i,.95,left=j-.475,height=.7,color=colors[2 if r.action_type=='Explore' else 4])
            ax.text(j,i,str(r.window_id),color='white',ha='center',va='center',fontsize=8)
    ax.set(yticks=[0,1,2],yticklabels=['10%','20%','40%'],xticks=range(1,25),xlabel='Decision round   /   cell = window ID')
    ax.legend(handles=[Patch(color=colors[2],label='Explore'),Patch(color=colors[4],label='Expand')],ncol=2,loc='lower right',bbox_to_anchor=(1,1),frameon=False)
    export('actions')
    fig,axs=plt.subplots(3,1,figsize=(14,5),sharex=True)
    for ax,m in zip(axs,['P2','P4','P5']):
        ax.set_facecolor('#edf0f5')
        for r in w[(w.method==m)&(w.budget==.4)].itertuples():
            ax.barh(1,5,left=r.start_s,color={'Expand':colors[4],'Explore':colors[2]}.get(r.action_type,colors[0]),height=.64,edgecolor='white',linewidth=.3)
        for r in focus[focus.method==m].itertuples():
            ax.barh(2,r.duration_s,left=r.start_s,color='#303a49' if r.matched else colors[5],height=.55)
        for r in p[(p.method==m)&(p.budget==.4)].itertuples():
            ax.barh(0,r.end_s-r.start_s,left=r.start_s,color=colors[4] if r.result=='TP' else colors[1],height=.55)
        ax.set(yticks=[0,1,2],yticklabels=['Pred','Observed','Truth'],xlim=(0,600),ylabel=m)
    axs[0].legend(handles=[Patch(color=c,label=l) for c,l in zip([colors[0],colors[2],colors[4],colors[1],colors[5]],['Static / seed','Explore','Expand or TP prediction','FP','FN'])],ncol=5,frameon=False,loc='lower left',bbox_to_anchor=(0,1))
    axs[-1].set_xlabel('Video time (s)   /   blank observation track = unseen')
    export('timeline')
    longest=focus.pivot(index='event',columns='method',values='longest_s')
    grouped(longest.loc[['E01','E02','E06','E09','E11'],['P2','P4','P5']],'Selected cases   /   longest continuous evidence','cases','Seconds')
    grouped(longest,'Longest continuous coverage by event   /   P6 full reference','longest','Seconds')
    _,axs=plt.subplots(1,2,figsize=(11,4))
    for ax,cols,labels,title in zip(axs,[['FP_A','FP_B','FP_D'],['FN_1','FN_3','FN_4']],[['A duplicate','B low tIoU','D no overlap'],['1 unseen','3 low tIoU','4 competition']],['False positives','False negatives']):
        d=main[cols].copy();d.columns=labels
        d.plot.bar(stacked=True,ax=ax,color=colors[:3],rot=0)
        ax.set(title=title,xlabel='',ylabel='Events');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=3,fontsize=8,frameon=False)
    export('errors')
    budgets=s[(s.tiou==.1)&(s.budget<1)].pivot(index='method',columns='budget',values='F1')
    budgets.columns=['10%','20%','40%']
    grouped(budgets,'Independent runs by total budget   /   tIoU 0.10','budgets','F1')
    def table(df):
        d=df.reset_index().round(4)
        return '| '+' | '.join(d.columns)+' |\n|'+'---|'*len(d.columns)+'\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in d.itertuples(index=False,name=None))
    q=a[a.budget==.4].copy()
    q['sign']=np.sign(q.reward)
    acts=q.groupby('action_type').reward.agg(positive=lambda x:sum(x>0),neutral=lambda x:sum(x==0),negative=lambda x:sum(x<0),net='sum')
    sens=s[s.budget>=.4].pivot(index='method',columns='tiou',values='F1')
    sens.columns=['0.10','0.30','0.50']
    report=f"""# TEG-PlanNet 阶段一 · 动态证据补充可行性

D01_20260913072532 前 600 秒，13 个 Walking 场景真值。以下为单视频离线缓存回放。**邻域扩展有助于连续观察，主阈值下没有观察到多轮规则优于固定扩展。** 当前没有学习式规划器。

## 相同预算下的任务质量

P0 均匀、P1 Top-K、P2 B5、P3 固定全局探索、P4 固定邻域、P5 动态规则均用 48 窗。P6 全观察 120 窗，仅供参考。主阈值为 0.10。predictions 为场景预测次数，count_error 为预测数减 13。起止时间逐条见 predicted_events.csv。

{table(main[['windows','TP','FP','FN','Precision','Recall','F1','predictions','count_error','mean_matched_tiou']])}

P5 的 F1 高于 P0、P1、P2 和 P3，但召回率低于这四组。相对 P2，预测由 47 次降到 27 次，计数高估由 34 降到 14，FP 减少 18，TP 也减少 2。P5 与 P4 精确率相同，P5 少 1 个 TP、少 2 个 FP，F1 低 0.0151。完整观察仍有 20 个 FP 和 2 个 FN。

![指标](figures/metrics.png)

## 连续性与覆盖的冲突

{table(main[['hits','mean_coverage','mean_longest_s','pieces','split','runs','Explore','Expand','empty_expands']])}

mean_longest_s 按全部 13 个事件取均值，未覆盖记零。pieces 是事件内部观测片段总数，split 是多段观察的事件数，runs 是整条时间轴上的连续观察段数。P5 比 P2 的平均最长时长增加 4.45 秒，分段事件由 8 降到 4，但命中从 13 降到 10。片段减少也受漏采影响。P4 同样命中 10 个，分段事件仅 3 个。P5 的均值优势受 E09 影响，去掉该例后 P2、P4、P5 的平均最长秒数依次为 {', '.join(f'{x:.3f}' for x in longest.drop('E09')[['P2','P4','P5']].mean())}。

![观察时间轴](figures/timeline.png)
![最长观察](figures/longest.png)

### 事后案例

- E09（299.027–394.636 秒）从 P2 的 5 秒、tIoU 0.0520 漏检变成 P5 的 49.636 秒、0.4393 命中。P4 的 20 秒已足以命中，多观察没有再增加 TP。
- E02（14.081–25.162 秒）从 0.919 秒增至 11.081 秒，P4 和 P5 均恢复匹配。E06 在三组均命中，P5 连续 5 秒。
- E11（443.521–527.169 秒）由 P2 的 10 秒和 P4 的 15 秒降至 P5 的 5 秒，最大 tIoU 0.0598，成为 P5 相对 P4 新增的漏检。
- E01、E04、E08 在 P4、P5 均完全未覆盖。相同初始集的 P3 也没覆盖 E04，故不能把三例全部归因于动态反馈。P2 与 P5 初始集构造不同，P4 与 P5 才是多轮反馈的直接对照。

![案例](figures/cases.png)

## 错误变化与动作收益

{table(main[['FP_A','FP_B','FP_D','FN_1','FN_3','FN_4']])}

A 为达到阈值的疑似重复，B 为重叠不足，D 为无真值重叠。FN 1、3、4 分别对应零覆盖、低 tIoU、匹配竞争。其余类别在主比较中均为零。P5 对比 P2 的 B 类减少 7，但比 P4 多 3。D 类不能直接认定为模型误识别。Full Scan 的竞争说明完整观察仍可能需要检查场景合并与真值边界。

![归因](figures/errors.png)

P5 追加动作的事后即时收益定义为相邻步骤 F1 差。初始 24 窗 F1 为 0.3243。以下分组只描述已执行路径，不等于单个动作的因果价值。

{table(acts)}

第 1 轮扩展窗口 69 增加 1 TP，F1 增 0.0541。第 2 轮扩展窗口 6 增加 1 FP。第 8 轮探索窗口 77 后 FP 增 2，随后扩展 76 和 72 使 FP 各降 1。第 12 轮探索 118 与第 18 轮扩展 4 各增加 1 TP。最后探索 92 增加 1 FP。所有扩展都出现 Walking 输出，空扩展降权分支未得到验证。出现预测并不保证有效。

![逐轮收益](figures/trajectory.png)
![动作](figures/actions.png)

## 预算与阈值敏感性

各档独立初始化，表内为 F1。

{table(budgets)}

P5 在三档均低于 P4。10% 下 P5 低于 P1、P3，连续性也没有稳定改善。20% 下 P5 高于 P2，仍比 P4 多 1 个 FP。计数接近不能单独作为成功依据，例如 10% 下 P2 恰好预测 13 次，却只有 3 个 TP。

![预算](figures/budgets.png)

40% 主比较及 P6 在不同 tIoU 下的 F1 如下。

{table(sens)}

在 0.30 和 0.50 时 P5 均高于 P4，说明排序依赖匹配标准。保留预设 0.10 为主结果，不按敏感性结果改阈值。

## 下一阶段

值得先验证未观测证据影响预测，现有结果不足以证明需要训练多步价值网络。首先在更多独立视频、不同事件长度和负样本场景收集多策略轨迹，按视频划分训练和验证，记录同一状态下备选动作的真实分支回放、即时和延迟收益、成本及不确定性。当前只有所选动作的收益，无法直接推断未选动作。其次对照固定邻域、随机合法邻域和多轮规划，固定种子集、动作比例与预算，检查长事件集中和短事件漏检。最后真实稀疏调用工具，独立管理不连续跟踪状态，检验缓存偏差和真实端到端耗时。需要人工核实的无真值重叠预测留待后续处理。

完整缓存可能含其他窗口的跟踪或时序信息。本次未训练、未执行新推理，也未验证跨视频泛化。详见 [实现审计](implementation_audit.md)。
"""
    (out/'feasibility_report.md').write_text(report,encoding='utf8')

if __name__=='__main__':render(Path(sys.argv[1]))
