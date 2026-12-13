from dataset import *

def figures(summary,plots):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def finish(name):
        plt.tight_layout();plt.savefig(H/'figures'/(name+'.png'),dpi=170);plt.close()
    h=read(RES/'training_history.csv')
    h[h.variant=='P7'].groupby('epoch')[['train_loss','val_loss']].mean().plot(title='P7 / mean loss by epoch')
    finish('loss')
    plots[plots.policy=='P7'].plot.scatter(x='true',y='pred',alpha=.15,title='P7 / test risk')
    finish('risk')
    a=read(RES/'action_value_metrics.csv')
    a.groupby('horizon')[['mae','rank_rho','top_hit']].mean().plot.bar(title='Candidate values and ranking')
    finish('actions')
    for ab,name in [(True,'ablation'),(False,'policies')]:
        fig,axes=plt.subplots(1,3,figsize=(14,4))
        for ax,(task,g) in zip(axes,summary.groupby('task')):
            z=g[g.policy.str.startswith('A' if ab else 'P')].copy()
            z['series']=z.policy+' '+z['mode']
            z.pivot(index='cap',columns='series',values='loss_mean').plot.bar(ax=ax,title=task,fontsize=8,legend=False)
        axes[-1].legend(loc='upper left',bbox_to_anchor=(1,1),fontsize=7)
        finish(name)
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,(task,g) in zip(axes,summary.groupby('task')):
        for key,d in g.groupby(['policy','mode']):
            ax.plot(d.observed_mean,d.loss_mean,'.-',label=' '.join(key))
        ax.set(title=task,xlabel='Windows',ylabel='Loss')
    axes[-1].legend(fontsize=6,loc='upper left',bbox_to_anchor=(1,1),ncol=2)
    finish('quality_cost')
    t=read(RES/'decision_log.csv')
    pd.crosstab(t[t.policy=='P7'].task,t[t.policy=='P7'].action,normalize='index').plot.bar(stacked=True,title='P7 / action allocation')
    finish('allocation')
    summary[summary['mode']=='adaptive'].groupby('policy')[['early_mean','wrong_stop_mean']].mean().plot.bar(title='Stopping rates')
    finish('stop')
    sub=t[(t.policy=='P7')&(t.task=='location')&(t['mode']=='adaptive')&(t.cap==48)&(t.seed==42)]
    for v,g in sub.groupby('video_id'):plt.plot(g.step,g.gain.cumsum(),'o-',label=v)
    plt.legend(fontsize=7);plt.ylabel('Cumulative F1 gain');plt.xlabel('Decision');finish('trajectory')

def report(complete,envs,summary=None,plots=None):
    task=read(DATA/'task_dataset.csv');v=read(DATA/'video_manifest.csv');labels=read(DATA/'annotation_manifest.csv')
    e=task[task.task=='existence']
    missing=v[~v.available]
    checks=read(RES/'sparse_verification.csv') if envs else None
    lines=['# 数据集核验','',f'20 个名额，已确定文件名 {v.video_id.notna().sum()} 个，已找到原片 {v.available.sum()} 个，已通过专业缓存核验 {len(envs)} 个。',
        f'原始标注对照完成 {(labels.status=="verified").sum()} 条，历史派生记录可用 {(labels.status=="archived").sum()} 条。Walking 共 {int(labels.Walking.sum())} 个。',
        f'存在性正例 {(e.answer=="true").sum()}，负例 {(e.answer=="false").sum()}。每条录像按固定一分钟区间构造，排除与不确定事件相交的查询。计数和定位按整段 600 秒。未将 Resting 映射为 Lying。',
        '历史七条来自完整审核归档，110 个确定事件和 1 个不确定事件。原始文件缺失时仅可作开发核验。','',
        '训练 12、验证 4、测试 4。历史七条均为训练用途，另选 5 条非标注试点与 8 条新录像。四条测试原片均未参加试点，D16 前缀仅进入测试。未证明前缀到物理机位的映射。','',
        '## 待复制原片','',
        '| 文件或名额 | 分组 | 历史字节数折算 MiB |','|---|---|---:|']
    for r in missing.itertuples():
        name=r.file_name if pd.notna(r.file_name) else f'名额 {r.slot}，待提供目录'
        est=f'{r.metadata_MiB:.1f}' if pd.notna(r.metadata_MiB) else '未知'
        lines.append(f'| {name} | {r.split} | {est} |')
    lines+=['',f'缺失文件合计 {int(missing.bytes.sum()):,} 字节（{missing.bytes.sum()/2**30:.3f} GiB）。','历史探测表记录了原片大小，待传文件到达后再次逐条核对。密度、光照、遮挡和行为分布尚需人工核实。','',
        '请同步 X-AnyLabeling 场景事件导出 events.csv、annotation_progress.csv。已核对的六条无需重复标注；请保留现有行并合并 D01 的原始记录。其余十三条完整审核 0–600 秒，包含无事件时段，不能以空事件表代替进度证明。']
    (REPORT/'dataset_report.md').write_text('\n'.join(lines),encoding='utf8')
    if not complete:
        (REPORT/'training_report.md').write_text('# 正式训练尚未执行\n\n未满足 20 条可核验录像和完整原始标注条件。已通过开发检查的录像数为 '+str(len(envs))+'。未拟合正式参数、未保存正式模型权重。engineering_checks.csv 如存在，仅为真实数据前后向及预算控制单元检查。',encoding='utf8')
        s='# 正式实验进度\n\n尚未完成训练或独立测试。'
        if envs:
            for row in checks.itertuples():
                s+=f'\n\n{row.video_id} 的稀疏复测共 {row.windows} 窗、{int(row.frames)} 帧、{int(row.behavior_calls)} 次时序推理，历史输出对齐为 {row.same}，概率最大差值 {row.probability_delta}，本次工具执行耗时 {row.expert_wall_s:.2f} 秒。该时间不含初始特征提取与规划网络。'
        for i,title in enumerate(['剩余风险预测','有限步可改善量预测','学习策略与固定规则','风险分支独立贡献','是否保留多步价值','任务间策略差异','自适应停止节省','等预算任务质量','独立测试稳定性','网络定型'],1):
            s+=f'\n\n{i}. {title}尚无正式证据。'
        s+='\n\n请先补齐数据。开发复现只验证代码一致性，不作正式泛化结论。'
    else:
        figures(summary,plots)
        (REPORT/'training_report.md').write_text('# 训练记录\n\n见 results/training_history.csv。各变体独立训练三种子，仅使用训练集标准化，按验证损失早停。',encoding='utf8')
        s='# 正式评估\n\n按原片汇总，种子标准差与逐视频结果应同时检查。低成本历史耗时和缓存回放不等同于在线端到端。\n\n'
        s+='\n~~~\n'+summary[['task','policy','mode','cap','loss_mean','loss_std','observed_mean','F1_10_mean','F1_30_mean','F1_50_mean']].round(4).to_string(index=False)+'\n~~~\n'
        s+='\n风险和动作误差见 risk_prediction_metrics.csv、action_value_metrics.csv。按任务与预算核对 P7 与 P3/P4/P5/P6 及 A0–A5，若验证收益不稳定，保留简化方案。测试集仅四条，未据此定型。'
    if (REPORT/'development_cv.md').exists():
        s+='\n\n[开发组交叉验证](development_cv.md)已单独完成，不能作为正式测试。详细输入复核见[转移审计](transfer_audit.md)。'
        if not complete:
            with (REPORT/'training_report.md').open('a',encoding='utf8') as h:
                h.write('\n\n另有六条训练组视频的计数与定位开发验证，三折、三种子、八种模型配置。权重仅在本地 development_weights 中。详见 [开发组结果](development_cv.md)。')
    (REPORT/'formal_experiment_report.md').write_text(s,encoding='utf8')
