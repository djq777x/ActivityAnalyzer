"""Descriptive summaries; seeds averaged within videos, not counted as videos."""
from dataset import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def make():
    d=RES/'development_cv'
    fig=H/'figures/development_cv';fig.mkdir(exist_ok=True,parents=True)
    def export(name):
        plt.tight_layout();plt.savefig(fig/(name+'.png'),dpi=155,bbox_inches='tight');plt.close()
    def table(df):
        return '| '+' | '.join(map(str,df.columns))+' |\n|'+'---|'*len(df.columns)+'\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in df.round(4).itertuples(index=False,name=None))
    settings=read(d/'settings.csv')
    assert len(settings)==72 and not settings.duplicated(['fold','policy','seed']).any()
    weights=LOCAL/'development_weights'/(d/'run_id.txt').read_text().strip()
    hist=read(d/'training_history.csv')
    risk=read(d/'risk_prediction_metrics.csv');values=read(d/'action_value_metrics.csv')
    raw=read(d/'predicted_answers.csv')
    assert raw.video_id.nunique()==6 and not raw.over.any()
    assert not raw[(raw['mode']=='fixed')&(raw.observed!=raw.cap)].shape[0]
    assert raw[raw['mode']=='adaptive'].observed.le(raw[raw['mode']=='adaptive'].cap).all()
    vals=['F1_10','F1_30','F1_50','precision','recall','count_error','observed','early','wrong_stop','loss','frames','behavior_calls','no_gain','expert_component_s','policy_s']
    per=raw.groupby(['video_id','task','policy','cap','mode'])[vals].mean().reset_index()
    by=per.groupby(['task','policy','cap','mode'])[vals].mean().reset_index()
    std=per.groupby(['task','policy','cap','mode'])[vals].std().reset_index()
    save(d/'video_mean.csv',by);save(d/'video_sd.csv',std)
    def wide(task,mode,col):
        sub=by[(by.task==task)&(by['mode']==mode)]
        return sub.pivot(index='policy',columns='cap',values=col).reindex(columns=[12,24,48])
    for name,prefix in [('policies','P'),('ablation','A')]:
        _,ax=plt.subplots(1,2,figsize=(12,4))
        for axis,(task,col) in zip(ax,[('location','F1_10'),('count','count_error')]):
            w=wide(task,'fixed',col)
            w[w.index.str.startswith(prefix)&(w.index!='P8')].plot.bar(ax=axis,rot=0,title=task+' / '+col)
            axis.legend(title='Windows',fontsize=8)
        export(name)
    _,axes=plt.subplots(1,3,figsize=(12,3.4))
    for i,ax in enumerate(axes):
        s=hist[(hist.policy=='P7')&(hist.fold==i+1)] if 'policy' in hist else hist[(hist.variant=='P7')&(hist.fold==i+1)]
        for seed,group in s.groupby('seed'):
            line=ax.plot(group.epoch,group.train_loss,label=str(seed))[0]
            ax.plot(group.epoch,group.val_loss,'--',color=line.get_color())
        ax.set_title(f'Fold {i+1} / dashed validation');ax.legend(fontsize=7)
    export('loss')
    sc=read(weights/'scatter.csv')
    _,axes=plt.subplots(1,2,figsize=(9,3.6))
    for ax,task in zip(axes,['location','count']):
        z=sc[(sc.task==task)&(sc.policy=='P7')]
        ax.scatter(z.true,z.pred,s=8,alpha=.18);ax.plot([0,1],[0,1],ls='--',color='gray')
        ax.set(title=task,xlabel='Observed loss',ylabel='Predicted risk')
    export('risk')
    values[values.policy=='P7'].groupby(['task','horizon'])[['mae','top_hit','rank_rho']].mean().plot.bar(figsize=(9,4),rot=20)
    export('value')
    _,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,task in zip(axes,['location','count']):
        for (p,m),g in by[(by.task==task)&by.policy.isin(['P3','P4','P5','P6','P7'])].groupby(['policy','mode']):
            ax.plot(g.observed,g.loss,'o-',label=p+' '+m)
        ax.set(title=task,ylabel='Mean loss',xlabel='Mean windows')
    axes[1].legend(fontsize=8,loc='upper left',bbox_to_anchor=(1,1));export('cost')
    sub=by[(by.policy=='P7')&(by['mode']=='adaptive')]
    sub.set_index(['task','cap'])[['early','wrong_stop','no_gain']].plot.bar(rot=25,figsize=(8,4))
    export('stopping')
    t=read(weights/'decision_trace.csv')
    t=t[(t.policy=='P7')&(t['mode']=='adaptive')]
    alloc=pd.crosstab([t.task,t.cap],t.action,normalize='index')
    alloc.plot.bar(stacked=True,rot=25,figsize=(8,4));export('actions')
    save(d/'allocation.csv',alloc.reset_index())
    _,ax=plt.subplots(figsize=(9,4))
    for v,z in t[(t.seed==42)&(t.task=='location')&(t.cap==48)].groupby('video_id'):
        ax.plot(z.step,z.gain.cumsum(),'o-',ms=3,label=v)
    ax.legend(fontsize=7);ax.set(xlabel='Step',ylabel='Cumulative F1 change',title='P7 / development trajectories');export('trajectory')
    core=by[(by['mode']=='fixed')&by.policy.str.startswith('P')&(by.cap>=48)]
    a=by[(by['mode']=='fixed')&by.policy.str.startswith('A')&(by.cap==48)]
    evalrisk=risk[risk.policy=='P7'].groupby(['task','target'])[['mae','rmse','spearman','calibration_gap']].mean().reset_index()
    evalval=values[values.policy=='P7'].groupby(['task','horizon'])[['mae','top_hit','rank_rho','regret']].mean().reset_index()
    save(d/'risk_summary.csv',evalrisk);save(d/'value_summary.csv',evalval)
    out=f"""# 六条开发录像的分组交叉验证

本报告属于开发数据补充分析，正式验证集和测试集未参与。仅使用原始标注核对通过的两条 D02、两条 D03、两条 D07，每个来源仅作一次折外评价。每折使用 3 条拟合、1 条开发验证、2 条折外观察，划分见 folds.csv。所有视频均有历史开发用途。D01 未用于拟合或评价。存在性仅有 6 个负例且集中于 D03，暂不训练该任务。

P6、P7、A0–A5 各 3 折 × 3 种子，共 72 个训练运行。每个视频先平均种子，再平均录像。P7 与 A0 使用同一配置和种子，不计为额外独立证据。固定预算 F1 越高越好，计数 MAE 越低越好。计数与定位分别择动作，表中为各自查询结果。

## 本批结果解释

1. 计数风险的平均 Spearman 为 0.548，定位为 −0.335。定位风险排序不可靠；计数的校准差仍大。
2. 有限可改善量预测与目标的平均秩相关分别为计数 −0.100、定位 0.028，未显示稳定预测能力。
3. 48 窗固定观察时，P7 定位 F1 为 0.3730 ± 0.0226（折外视频均值的种子标准差），高于 B5 0.3002，但六条折外视频的三种子均值均低于 P5。计数 MAE 11.78 ± 0.63，优于 P5 13.50。高预算计数误差反而大，需核查误报累积和场景拆合。
4. 去除风险头的 A1 在 48 窗定位 F1 达 0.4071、计数 MAE 11.33。固定预算下风险头的额外贡献没有得到支持。
5. 单步 A2 在 48 窗定位得分 0.3871，高于 A0，但计数较弱。20% 与 10% 下二者排序有变化。多步价值未稳定受益，建议把单步滚动作为简化对照。
6. 48 窗上限的自适应轨迹中，计数 Explore 占全部决策 9.70%，定位 24.32%。两任务的动作分布有差异，不能据此确认任务编码有独立收益。
7. P7 自适应定位平均 41.83 窗，比 48 窗节约 12.85%，F1 由 0.3730 变为 0.3700，但有 44.44% 查询触发预定义错误早停。计数平均 38.22 窗，MAE 从 11.78 增至 12.83。没有等比例墙钟节省的证据。
8. 主阈值下的优势随预算与基线变化。48 窗的 tIoU 0.30 下 P7 优于 P5，0.50 下未超过 P5，不能只依据 0.10 作结论。
9. 仅是开发组内部验证。六条数据都参与过前期开发，不是独立测试，D16 未参与。
10. 暂不定型。优先检查风险校准、低照度无时序输出及场景级边界匹配，再用已冻结的开发验证集决定是否保留多步头。不能用独立测试集选择结构。

## 定位 F1，主阈值 0.10

{table(wide('location','fixed','F1_10').drop(index='P8').reset_index())}

## 计数 MAE

{table(wide('count','fixed','count_error').drop(index='P8').reset_index())}

## 48 窗与全扫描参考的定位敏感性

{table(core[core.task=='location'][['policy','cap','precision','recall','F1_10','F1_30','F1_50']])}

## 内部消融，48 窗

{table(a[['task','policy','F1_10','F1_30','F1_50','count_error']])}

A0 完整，A1 无风险头，A2 单步，A3 无任务输入，A4 强制固定预算，A5 规则选窗。固定预算下 A4 与 A0 应相同。风险头在固定预算下主要通过联合监督影响共享特征。自适应策略请单独核对停止行为。

## P7 自适应决策

{table(sub[['task','cap','observed','early','wrong_stop','no_gain','F1_10','count_error']])}

wrong_stop 为全部查询中未耗尽预算且定位 F1 低于 0.90 或计数不准确的比例。注意错误早停并不代表追加观察必然能修复错误。计数查询关注 count_error，定位查询关注 F1。窗口节约与真实端到端耗时需分开。

## P7 风险和动作预测

{table(evalrisk)}

{table(evalval)}

计数回归尺度为绝对计数误差除以 20。可改善量仅覆盖六候选、最多三步的局部搜索。排序相关只在非恒定候选组可定义。模型权重和逐决策记录只保存在工位。不同预算、不同种子、逐视频统计分别见 policy_comparison.csv、task_metrics.csv、per_video_results.csv 和 video_sd.csv。仅 6 条录像，不能从大量相关状态推断显著性。专家时间来自逐窗缓存，未重新实测学习式策略端到端延迟。
"""
    if (d/'run_id.txt').read_text().strip()!='2700fa1dda8097bd':
        out=out.split('## 本批结果解释')[0]+'## 定位 F1，主阈值 0.10'+out.split('## 定位 F1，主阈值 0.10')[1]
    for name in ['loss','risk','value','policies','ablation','cost','actions','stopping','trajectory']:
        out+=f'\n![{name}](../figures/development_cv/{name}.png)\n'
    (REPORT/'development_cv.md').write_text(out,encoding='utf8')
if __name__=='__main__':make()
