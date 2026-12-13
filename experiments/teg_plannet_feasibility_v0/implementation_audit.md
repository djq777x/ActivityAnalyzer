# 实现与复现审计

本地 september-pilot 基线 e7677cab。以项目根目录为当前目录，使用已有 rtdetr 环境和本地归档运行以下命令，目标目录须不存在。

```text
python -B experiments/teg_plannet_feasibility_v0/run_experiment.py experiments/teg_v0_reproduction
```

依赖 Python、NumPy、Pandas、SciPy、Matplotlib。输入文件的项目相对路径和 SHA-256 见 source_hashes.csv。仅拉取本次结果不能替代未发布的历史缓存。冻结配置先于回放保存，两次运行使用同一配置，未根据结果调参。

## 数据边界

- D01_20260913072532 原片本地存在。未读视频帧。环境独占 full_scan_predictions.csv，共 7845 条、120 个 5 秒窗，检查时间范围、四类标签与置信区间。字段为 window_id、track_uid、start_s、end_s、pred、walking_probability。概率仅为 Walking 分值，不能代表其他类别置信度；track_uid 不跨窗关联。个体记录仅由环境在动作后揭示和聚合。无框坐标或独立核验工具。
- 规划器仅接收当前状态字典，包括任务、历史动作、预算、已观察区间、空白分布、场景边界及概率摘要和全量低成本得分。代码模块隔离，无文件读取接口，不是操作系统级安全沙箱。完整预测与真值匹配表只在所有轨迹封存后由评价模块读取。P6 同样逐窗回放。历史连续缓存可能带入其他窗的信息，不能等同真实稀疏调用。
- 原 B5 实现和分数来源见 tes_sampler_b5_final_ablation/final_b5.py、implementation_audit.md。使用 window_evidence.csv.gz 中预归一化的 G、C 等权平均，核对归档已选窗分数。历史 Global 帧差计算 62.979529 秒，CLIP 含解码墙钟 104.6720399 秒，二者口径不同。新特征提取、新模型调用均为零。cached_calls 统计历史时序输出条数，缓存耗时不计为真实推理。
- 本次使用的真实标签按视频、walking 过滤，核对唯一 ID 和时间对。场景仅在连续观察段内按 40 ms 合并。先最大化达到阈值的一对一匹配数量，再最大化总 tIoU。三档阈值核对 P0–P2 和 P6 归档预测时间、匹配 ID、结果、最大 tIoU 和覆盖秒数。主阈值另核对上一轮逐事件最长覆盖与 FN 类型。

## 预置规则与日志

探索对当前已选或已承诺集合增量计算 B5 加权覆盖增益，时间核 max(0,1−距离秒数/15)，同分取早。扩展只允许 40 ms 内接触连续段两端的候选，按无空扩展历史、连接两段、融合分、扩展后连续时长、较早 ID 依次排序。空扩展指新窗无 Walking 输出。P4 只基于种子生成候选排序，P5 每步刷新。P4/P5 每四轮及最后一轮保留探索，余下无合法扩展则探索。P3 完整预排探索。固定批次按承诺顺序回放，前缀指标并非单独训练或优化的低预算方法。

decision_trace.csv 的 step_id 包含初始窗，round_id 为追加轮次，budget_before/after 以剩余窗计。events_after 记录候选区间、接边、所属段前后缺口、平均及最大 Walking 概率。new_events 统计与上轮任一预测无正时长重叠的新场景。offline_evaluation_trace.csv 仅事后生成，task_error=FP+FN，reward=ΔF1。两表按 method、budget、step_id 关联。predicted_events 与事件完整性表使用主阈值。FP A–E、FN 1–5 依次沿用上轮疑似重复、低重叠、竞争、无重叠、未知和零覆盖、无预测、低重叠、竞争、未知。主表预测次数是输出场景数，不是个体调用数。
