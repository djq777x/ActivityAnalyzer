# TEG-PlanNet 按原片留一的开发验证

入口在 ActivityAnalyzer 仓库根目录运行。沿用上级项目的依赖、数据根目录及冻结划分。环境为原 rtdetr Python 环境。默认仅读取已生成的专业模型缓存。原始视频、私有标注、逐窗口推理和检查点不随 Git 发布。

```powershell
python -B experiments/teg_plannet_formal/loo7/run.py
python -B experiments/teg_plannet_formal/loo7/run.py --audit-only
```

第二条仅汇总、重绘及校验，需本地完整检查点和轨迹。检查点由 run_id.txt 定位，在 local 下按折号、策略和种子存储。相同输入使用已完成的 best.pt 和归一化参数，重放评价。核对哈希失败时应先检查来源，不能跳过检查。

## 增量运行

复用上级 src/run_pipeline.py 的 prepare、V1 分支生成、专业工具和缓存签名。新增冻结队列中的开发视频及对应有效标注后，使用 --refresh 和 --n 指定开发片总数。示例如下。

```powershell
python -B experiments/teg_plannet_formal/loo7/run.py --refresh --n 8 --output-name loo_dev8
```

入口将代码复制到同级新目录，避免覆盖本次发布的统计表。保持仓库根目录为工作目录。设置 TEG_VIDEO_ROOT、TEG_ANNOTATIONS、TEG_FFMPEG 及上级专业模型依赖。refresh 更新上级盘点清单，按原协议核验映射、调用缺失的专业缓存和分支生成，完整签名相同则复用。仅纳入 frozen_cohort.csv 的 train 视频，独立 val/test 不会并入。缺少视频或标注时检查上级 data 下清单。超出冻结队列的源需另建数据版本。旧的 20 片实验仍用上级入口。

## 文件索引

- formal_experiment_report.md 汇总数据、算法、对比和失败案例。interpretation.md 记录七条视频的结果解读，不随续算自动重写。
- folds.csv、cache_check.csv、annotation_check.csv、validation_check.csv 记录分组和复算。验证程序核对全部权重哈希、拟合统计，并对每折各结构种子 42 的门限重放。
- training_history.csv、settings.csv 记录优化曲线、最佳轮、停止参数和权重摘要。P7 adaptive 即 A0，P7 fixed 即 A4，二者共享同一训练过程。
- risk.csv、value.csv 记录每折每个种子的预测质量。risk_summary.csv 和 value_summary.csv 中标准差以视频为单位。regret 为限定候选内最优收益减所选收益。
- by_seed_video.csv、per_video_results.csv、task_metrics.csv、seed_dispersion.csv 依次为原片与种子组合、片内跨种子平均、原片宏平均和跨种子波动。固定基线只有一次，标准差未定义留空。存在性按片内查询计算，特异度排除无负例的片。
- policy_comparison.csv、ablation_results.csv、paired_comparison.csv、allocation.csv 分别为策略对比、消融、配对胜负、初始采样后的动作数。
- stop_analysis.csv、continuation.csv 比较门限停止与同权重继续至上限。提前停止后无法达标与继续观察确有改善是两个指标。后者由实际固定轨迹对照计算。
- runtime_statistics.csv 记录回放及历史成本。failure_cases.csv 为损失非零的核心策略样本。failure_breakdown.csv 逐视频、种子和预算分解所有定位策略的 FN 和 FP。unseen 表示无观测，no_prediction 表示已覆盖无重叠预测，boundary 表示 tIoU 不足，competition 表示达到阈值但未分配。fp_unaligned 表示无真值重叠，fp_boundary 和 fp_competing 分别表示阈值不足及匹配竞争。详细时间仅在本地 local 对应运行目录下的 event_diagnostics.csv。
- plots 包含训练、风险、动作价值、成本、消融和逐步回放图。没有模拟推理结果。
