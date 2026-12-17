# TEG-PlanNet risk value v2

从 september-pilot 的 d991102 代码和原工作站的七折私有缓存复现。Python 3.10、PyTorch 2.5.1+cu121，CPU 两线程，沿用正式实验环境。为复用 environment，导入旧混合模块和 transformers，不实例化语言模型，不下载权重。以下命令在本目录执行，建议使用新的输出副本。

```powershell
$env:ACTIVITY_LOCAL = 'E:\djq\ActivityAnalyzer-september-pilot'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$py = 'D:\conda\envs\rtdetr\python.exe'
& $py -B -X utf8 risk.py
& $py -B -X utf8 verify.py
& $py -B -X utf8 replay.py
& $py -B -X utf8 replay.py --stop
& $py -B -X utf8 summary.py
```

ACTIVITY_LOCAL 指向保有真实数据的原项目，须具备 formal 下的 task_dataset.csv、local 各视频决策和视觉缓存、loo7/local 原检查点及 heldout.csv，以及 D01 的 integration 缓存。experiment_config.json 为协议快照，原超参数由正式实验配置读取。local 内保存模型、派生标签、冻结前缀。仅对本次自己生成的前缀使用 --stop。逐查询表含人工派生标签，仅本地保留。

- risk.py 按原 balanced 规则选训练行，原有 R/I/G1 三项附加 M。risk_diagnostics.csv 为历史留出状态上的原 A2，risk_prediction_results.csv 并列 A2M。M_reference.csv 使用五个拟合视频的同任务状态中位数。verify.py 校验历史汇总误差。
- replay.py 保留全菜单决策。P0 均匀，P1 均匀加 CLIP，P3 B5，P4 固定邻域优先队列，P5 V0，P8 全扫。P4 只取原队列中当前六项合法的第一项，若无则取当前菜单首项，因此与旧无菜单限制的 P4 有差异。A2 和 A2M 每轮评估全部六项。decision_trace.csv.gz 为可直接用 pandas 读取的压缩 CSV。pool 和 G 按候选原序，idx 从零开始。net_gain 为最大预测价值减本折原价格，固定预算只记录，不扣减选窗。gains 是决策结束后对六分支计算的真实单步收益。action_value_results.csv 按视频、种子、任务和预算汇总，全部并列和部分并列分列，Spearman 排除常量向量。
- summary.py 先按视频和种子汇总再等权平均。F1_10 等列只解释定位任务，count_error 为计数 MAE，RMSE 先平均平方再开方。视频标准差针对每视频跨种子均值，种子标准差针对每种子跨视频均值。存在性覆盖按视频平均，分类准确率、敏感度、特异度及 F1 按已答查询合计。NaN 为空，不能按零解释。真值不参与决策，估计标签和反事实只在训练或评价使用。
- stop_analysis.csv 中 early 是提前停止比例，wrong 为提前停止且超原误差上限或存在性拒答的比例，wrong_given_stop 以提前停止为分母，worse 表示停止后损失比原固定预算大。低收益停不算成功。原二元训练损失沿用未检出记 0，面向用户的未完整观察且没有阳性证据保留拒答。

