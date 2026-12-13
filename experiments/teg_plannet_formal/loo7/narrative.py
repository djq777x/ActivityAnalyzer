import pandas as pd
import numpy as np
def write(o):
    def get(n):return pd.read_csv(o/(n+'.csv'))
    a=get('cache_check');s=get('task_metrics');p=get('per_video_results')
    r=get('risk_summary');g=get('value_summary');ch=get('settings');st=get('stop_analysis')
    pair=get('paired_comparison');alloc=get('allocation')
    n=len(a)
    def val(m,t,k,mode='fixed'):
        return s[(s.policy==m)&(s.task==t)&(s.cap==k)&(s['mode']==mode)].iloc[0]
    def pm(x,c):return f'{x[c]:.3f} ± {x[c+"_sd"]:.3f}'
    def table(headers,rows):
        def fmt(x):return f'{x:.3f}' if isinstance(x,float) else str(x)
        return '\n'.join('| '+' | '.join(map(fmt,line))+' |' for line in [headers,['---']*len(headers),*rows])+'\n'
    lines=[f"""# TEG-PlanNet 七源开发集实验

本次共 {n} 条原片，每条仅取前 600 秒。以 Walking 为唯一目标，使用 {a.walking.sum()} 个场景事件。按原片留一，每折剩余视频中按排序向后轮转三位选出一条内部验证，另外 {n-2} 条拟合。三种随机种子先在片内取平均，再对原片等权统计均值与样本标准差。对照策略只运行一次。D01 参与过开发，使用去重历史记录，另六条的原始标注已核验。这些录像来自四个机位编号，未按机位留出，独立测试集未启用。

## 数据与训练

冻结 RT-DETR、ByteTrack、RA-TMFNet、B5 和场景评价。完整缓存共 {a.frames.sum()} 帧，{a.calls.sum()} 次行为调用。逐视频复核见上级 results/video_audit.csv。窗口长 5 秒，连续观测段内按 40 ms 容差合并，不跨空档，一对一最大匹配数优先，再最大化匹配 tIoU。未识别不等价于未发生。

V1 枚举 {a.roots.sum()} 个物理状态、{a.states.sum()} 个带任务的状态、{a.actions.sum()} 个候选动作和 {a.branches.sum()} 条含根的分支记录。R 为当前任务损失，I 为最多三步含不动时可降低的最大损失，G 为指定首动作后恰好走 h 步的最佳损失下降。离线最优值仅作监督与局部参照。缺失步长不进损失。定位损失为 1−F1@0.1，计数为绝对误差除以 20，存在性为错误指示。每个根保留一次定位、一次计数及按根序号轮转的一个存在性查询，合计 {3*a.roots.sum()} 个训练候选样本。评价保留所有有效查询。四个涉及不确定时段的分钟查询排除，整段定位与计数只用确定 Walking，仍可能有标注不确定性。

网络为 128、64 单元 MLP，状态和动作输入按拟合片标准化。AdamW、学习率 0.001、Huber 损失、至多 100 轮、耐心 15、种子 42/43/44。共 {len(ch)} 次训练，最佳轮次中位数 {ch.best_epoch.median():.1f}。P7 有 {ch[ch.policy=='P7'].parameters.iloc[0]} 个参数，A2 有 {ch[ch.policy=='A2'].parameters.iloc[0]} 个。按内部验证损失选权重。窗口代价从 0、0.002、0.01 选择，风险门限从 0.05、0.10 选择，在验证平均损失距最优不超过 0.02 的方案中优先少用窗口。未用留出片选门限。

## 相同实际观察预算

P0 均匀，P1 均匀加 CLIP，P2 均匀加融合 Top-K，P3 原 B5，P4 固定邻域，P5 V0，P6 仅单步，P7 完整，P8 Full Scan。动态策略以一半预算 B5 起步。定位与计数为两个独立查询，动作序列可不同。窗口上限分别为 12、24、48，占 10%、20%、40%。P8 是 120 窗口参考。"""]
    rows=[]
    for k in [12,24,48,120]:
        for m in (['P8'] if k==120 else ['P'+str(i) for i in range(8)]):
            l=val(m,'location',k);c=val(m,'count',k);e=val(m,'existence',k)
            rows.append([k,m,pm(l,'F1_10'),l.F1_30,l.F1_50,pm(c,'count_error'),c.count_rmse,e.accuracy])
    lines.append(table(['窗口','方法','定位 F1@.1','@.3','@.5','计数 MAE','计数 RMSE','存在准确率'],rows))
    lines.append('## 逐视频固定 48 窗口')
    z=p.query("cap==48 and mode=='fixed' and task=='location'").pivot(index='video_id',columns='policy',values='F1_10')
    lines.append(table(['原片','B5','固定扩展','V0','单步带风险','完整'],[[v,*row[['P3','P4','P5','A2','P7']]] for v,row in z.iterrows()]))
    lines.append('## 内部消融与配对结果\n\nP7 每次以第 2 步价值选动作，剩一步时用第 1 步，第 3 步仅辅助监督。A1 去风险和可改善量，A2 仅单步价值并保留风险头，A3 屏蔽显式任务和查询特征，A5 规则选动作加学习式停止。A0 对应 P7 自适应，A4 对应同权重固定预算。固定预算下风险仅通过联合训练起作用。')
    lines.append(table(['策略','模式','上限','定位 F1','定位窗口','计数 MAE','计数窗口','存在准确率'],[[m,mode,k,val(m,'location',k,mode).F1_10,val(m,'location',k,mode).observed,val(m,'count',k,mode).count_error,val(m,'count',k,mode).observed,val(m,'existence',k,mode).accuracy] for k in [12,24,48] for mode in ['fixed','adaptive'] for m in ['P7','A1','A2','A3','A5']]))
    lines.append('与 P7 比较，正数代表 P7 降低损失。胜平负按片统计，不能把三个预算当作独立重复。')
    lines.append(table(['任务','对照','12','24','48','48 胜/平/负'],[[t,m,*q.loss_reduction,f'{q.wins.iloc[-1]}/{q.ties.iloc[-1]}/{q.losses.iloc[-1]}'] for (t,m),q in pair[pair.task!='existence'].sort_values('cap').groupby(['task','baseline'])]))
    lines.append('## 风险和动作价值\n\n基线为每折拟合片全部同任务状态标签的中位数。末列为真实平均风险或局部可改善量，后者是有限分支可达的平均最大降损。相关只在有定义时统计。')
    lines.append(table(['任务','目标','P7 MAE','常数 MAE','Spearman','校准差','标签均值'],[[w.task,w.target,pm(w._asdict(),'mae'),w.median_mae,w.spearman,w.calibration_gap,w.oracle_mean] for w in r.query("policy=='P7'").itertuples()]))
    lines.append(table(['任务','步长','价值 MAE','平均可排序状态数/片','排序相关','最优集合命中','平均遗憾'],[[w.task,w.horizon,w.mae,w.rank_defined,w.rank_rho,w.top_hit,w.regret] for w in g.query("policy=='P7'").itertuples()]))
    lines.append('大量候选收益相同时，任何并列最优选择均算命中。高命中不保证具备排序能力。')
    lines.append('## 自适应停止与成本\n\n提前停止且存在性答错、计数误差非零或定位损失大于 0.10 记为错误停止，分母为全部查询。该指标不证明继续观察必能修复。相近质量沿用损失增加不超过 0.02 的描述口径。')
    lines.append(table(['任务','上限','窗口','提前率','错误停止率','省窗比例','损失变化','相近或更好','帧数','行为调用'],[[w.task,w.cap,w.observed,w.early,w.wrong_stop,w.saving,w.loss_change,w.comparable,w.frames,w.behavior_calls] for w in st.query("policy=='P7'").itertuples()]))
    lines.append('窗口对应帧数和调用来自历史真实记录加总，重复查询未共享开销。policy_s 含候选构造与决策，replay_s 使用起始状态缓存。expert_component_s 为历史三个专业模块分项和。未测在线端到端，end_to_end_s 留空。')
    lines.append(table(['自适应 P7 任务','48 窗口探索','扩展','STOP'],[[w.task,w.Explore,w.Expand,w.STOP] for w in alloc.query("policy=='P7' and mode=='adaptive' and cap==48").itertuples()]))
    lines.append('## 失败案例')
    worst=(z.P7-z.P5).idxmin()
    f=p.query("video_id==@worst and task=='location' and cap==48 and mode=='fixed' and policy=='P7'").iloc[0]
    lines.append(f'{worst} 在 48 窗口下相对 V0 的定位差值最小。P7 为 {f.F1_10:.3f}，V0 为 {z.loc[worst,"P5"]:.3f}。P7 三种子平均 FP {f.FP:.2f}，未覆盖 FN {f.unseen:.2f}，已覆盖但未匹配 FN {f.covered_FN:.2f}。未匹配预测不能直接认定为分类错误。')
    w=p.query("policy=='P7' and mode=='adaptive' and task=='count'").nlargest(1,'count_error').iloc[0]
    lines.append(f'自适应计数误差最大的一组为 {w.video_id}，预算 {w.cap}，平均观察 {w.observed:.1f} 窗口，预测 {w.predictions:.2f}，真值 {w.true_count:.0f}。计数偏差会同时受漏检和碎片预测影响。逐种子详情见 failure_cases.csv。')
    ex=val('P7','existence',48)
    lines.append(f'存在性只有两条 D03 含负例。始终回答有的逐片宏准确率为 {ex.always_yes:.3f}，P7 固定 48 窗口为 {ex.accuracy:.3f}，含负例片的宏特异度为 {ex.specificity:.3f}。未完整观察且无阳性在评价中按否处理，另记 uncertain。')
    if n!=7:
        lines[0]=lines[0].replace('七源',str(n)+' 源').replace('另六条的原始标注已核验。这些录像来自四个机位编号','原始七条中另六条的原始标注已核验。新增来源见上级清单').replace('四个涉及','涉及')
        lines[-1]=lines[-1].replace('只有两条 D03 含负例','的正负例分布见 annotation_check.csv')
    (o/'formal_experiment_report.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')
