# D01 · Walking 错误归因

单视频探索性验证，D01_20260913072532 前 600 秒，按时间顺序将 13 个唯一事件记为 E01–E13。Full Scan 观察全部 120 窗，其余主比较各 48 窗。**B5 比 Top-K 多覆盖 2 个事件，净增 1 个 TP，却净增 11 个 FP，F1 从 0.4167 降至 0.3667。** 相比 Uniform，B5 的 TP 数相同，少 1 个 FP，命中的事件有差别。

## 1 · 复核与互斥计数

| method | budget | tp | fp | fn | runs | f1 | fpA | fpB | fpC | fpD | fpE | fn1 | fn2 | fn3 | fn4 | fn5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Full Scan | 1.0 | 11 | 20 | 2 | 1 | 0.5 | 7 | 7 | 0 | 6 | 0 | 0 | 0 | 0 | 2 | 0 |
| Uniform | 0.4 | 11 | 37 | 2 | 48 | 0.3607 | 5 | 16 | 0 | 16 | 0 | 0 | 0 | 2 | 0 | 0 |
| Top-K | 0.4 | 10 | 25 | 3 | 27 | 0.4167 | 5 | 11 | 0 | 9 | 0 | 2 | 0 | 1 | 0 | 0 |
| B5-Full | 0.4 | 11 | 36 | 2 | 46 | 0.3667 | 5 | 16 | 0 | 15 | 0 | 0 | 0 | 2 | 0 | 0 |

runs 是相邻入选窗口合成的连续观测段数。A 为达到阈值但真值已被占用的疑似重复，B 为有正重叠但最大 tIoU 不足，C 为排除 A 后的竞争，D 为无 Walking 真值重叠，E 为未知。FN 1–5 依次为零覆盖、无重叠预测、低 tIoU、竞争、未知。最大匹配下，未匹配预测与未匹配真值之间不可能仍有合格边，故按上述优先级 C 为零。

![FP](figures/fp_types.png)
![FN](figures/fn_types.png)

**B5 的 36 个 FP** 包含 A 5、B 16、D 15。**Uniform 的 37 个 FP** 包含 A 5、B 16、D 16。两者构成接近，但没有起止完全相同的同类 FP，不能断言有相同的视觉成因。B5 与 Top-K 按起止与类别精确相交有 17 条，B5 独有 19 条、Top-K 独有 8 条。净差为 D +6、B +5、A 0。时间边界改变也会改变这项交集，净差不等同于 11 个可单独定位的新增错误。

B5、Uniform、Top-K 的 FP 中分别有 36、37、14 条处于孤立 5 秒窗，36、36、20 条距未观测缺口不超过 40 ms。Full Scan 均为零。明细中 touch_window 指端点精确触及任一入选窗边界，within_40ms 为邻近标记，gap_before/after 指所在连续段前后紧邻空白，near_gap 指预测靠近该空白。所有预测均在单个连续段内。这些属性可能共现，不能作为额外错误累加。

## 2 · 覆盖与连续性

| method | hit | seconds | pieces | split | mean_longest | multi_pred |
|---|---|---|---|---|---|---|
| Full Scan | 13 | 347.458 | 13 | 0 | 26.728 | 6 |
| Uniform | 13 | 139.054 | 32 | 6 | 4.444 | 7 |
| Top-K | 11 | 140.125 | 22 | 5 | 6.179 | 6 |
| B5-Full | 13 | 133.675 | 32 | 8 | 4.41 | 8 |

hit 为正时长命中数，seconds 为逐事件覆盖秒数之和，pieces 为事件内观测段总数，split 为多段观测事件数，mean_longest 为每事件最长连续秒数的均值（含零），multi_pred 为重叠多个场景预测的事件数。同一预测可接触多个真值，逐事件片段数不可直接当作 FP。

![连续观察](figures/longest_s.png)
![预测数](figures/prediction_count.png)
![覆盖与匹配](figures/coverage_iou.png)

Top-K 的连续段整体更长，但完全漏掉 E01、E06。B5 补回两者，同时丢失 E09。B5 和 Uniform 都将真值切成 32 段，Full Scan 仅 13 段。稀疏观察会打断观测，**没有证据表明 A 类重复随之增加**，三种稀疏方法均为 5，Full Scan 为 7。B 类则由 7 增至 11–16。预测自身也可在连续观测下断开。

按 TP / FN 分组的平均覆盖率、平均最长连续秒数如下。B5 的 TP 两项均较高，但 Uniform 的 FN 平均最长时间反而更长。事件长短、零覆盖和一对一竞争都会影响比较，13 个事件反复评价不能视为独立样本。

| method | matched | coverage | longest_s |
|---|---|---|---|
| B5-Full | False | 0.2369 | 2.9595 |
| B5-Full | True | 0.4526 | 4.674 |
| Full Scan | False | 1.0 | 6.601 |
| Full Scan | True | 1.0 | 30.3869 |
| Top-K | False | 0.0325 | 0.3063 |
| Top-K | True | 0.4427 | 7.9408 |
| Uniform | False | 0.3954 | 5.0 |
| Uniform | True | 0.4343 | 4.3425 |

## 3 · 全部主比较漏检与关键时间轴

| method | event_no | event_id | start_s | end_s | covered_s | longest_s | max_tiou | result |
|---|---|---|---|---|---|---|---|---|
| Full Scan | 1 | c28ef8ea50a9 | 4.84 | 8.441 | 3.601 | 3.601 | 0.12417 | competition |
| Full Scan | 6 | 68f796281d6a | 123.251 | 132.852 | 9.601 | 9.601 | 0.15004 | competition |
| Uniform | 9 | 76ff9c1ef11e | 299.027 | 394.636 | 39.636 | 5.0 | 0.05198 | below_tiou |
| Uniform | 11 | 75a7a9dd8870 | 443.521 | 527.169 | 31.479 | 5.0 | 0.05974 | below_tiou |
| Top-K | 1 | c28ef8ea50a9 | 4.84 | 8.441 | 0.0 | 0.0 | 0.0 | unsampled |
| Top-K | 2 | 8eb4383f8067 | 14.081 | 25.162 | 1.081 | 0.919 | 0.06062 | below_tiou |
| Top-K | 6 | 68f796281d6a | 123.251 | 132.852 | 0.0 | 0.0 | 0.0 | unsampled |
| B5-Full | 2 | 8eb4383f8067 | 14.081 | 25.162 | 1.081 | 0.919 | 0.04558 | below_tiou |
| B5-Full | 9 | 76ff9c1ef11e | 299.027 | 394.636 | 35.973 | 5.0 | 0.052 | below_tiou |

- E09 长 95.609 秒。B5 分 8 段观察 35.973 秒，9 条重叠预测全为 B，Top-K 为 1 TP 和 6 B。禁止跨空白合并时，最大 tIoU 不超过最长连续覆盖除以真值时长。B5 和 Uniform 上限仅 5/95.609 ≈ 0.0523；Top-K 连续观察 25 秒，实得 0.2611。此例明确支持连续性限制。
- E11 长 83.648 秒。B5 与 Top-K 均有 10 秒连续段，最大 tIoU 0.1195，Uniform 最长 5 秒，未达阈值。B5 比 Top-K 多 2 条重叠 FP。E02 则是两端擦过，B5 和 Top-K 总覆盖 1.081 秒、最长 0.919 秒，低于所需的 1.1081 秒。
- Full Scan 的场景 0（1–30 秒）匹配 E02，场景 6（106.009–170 秒）匹配 E07。E01、E06 虽达到阈值，均因共享预测而落选。增加观察无法补足这两次匹配竞争。是否有个体交替、标注分段或合并过宽，仍需复核。
- 四组主比较没有 FN2。场景级有重叠预测不能证明模型识别到了标注对应的个体。D 类可能涉及漏标、边界偏差或分类错误，不能据此估算模型真实误识别率。

![E09](figures/E09.png)
![E11](figures/E11.png)
![E01](figures/E01.png)
![E06](figures/E06.png)

## 4 · 低预算复核

| method | budget | tp | fp | fn | runs | f1 | fpA | fpB | fpC | fpD | fpE | fn1 | fn2 | fn3 | fn4 | fn5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Uniform | 0.05 | 2 | 5 | 11 | 6 | 0.2 | 0 | 4 | 0 | 1 | 0 | 8 | 0 | 3 | 0 | 0 |
| Top-K | 0.05 | 2 | 4 | 11 | 6 | 0.2105 | 0 | 4 | 0 | 0 | 0 | 9 | 0 | 2 | 0 | 0 |
| B5-Full | 0.05 | 2 | 4 | 11 | 6 | 0.2105 | 0 | 4 | 0 | 0 | 0 | 9 | 0 | 2 | 0 | 0 |
| Uniform | 0.1 | 2 | 10 | 11 | 12 | 0.16 | 0 | 5 | 0 | 5 | 0 | 7 | 0 | 4 | 0 | 0 |
| Top-K | 0.1 | 4 | 8 | 9 | 10 | 0.32 | 1 | 6 | 0 | 1 | 0 | 8 | 0 | 1 | 0 | 0 |
| B5-Full | 0.1 | 3 | 10 | 10 | 12 | 0.2308 | 0 | 8 | 0 | 2 | 0 | 6 | 0 | 4 | 0 | 0 |
| Uniform | 0.2 | 6 | 19 | 7 | 24 | 0.3158 | 1 | 10 | 0 | 8 | 0 | 3 | 0 | 4 | 0 | 0 |
| Top-K | 0.2 | 6 | 16 | 7 | 16 | 0.3429 | 0 | 9 | 0 | 7 | 0 | 6 | 0 | 1 | 0 | 0 |
| B5-Full | 0.2 | 6 | 18 | 7 | 24 | 0.3243 | 0 | 10 | 0 | 8 | 0 | 4 | 0 | 3 | 0 | 0 |

5% 时 B5 完全漏掉 9 个，10% 时 B5 比 Top-K 少漏采 2 个，却多 3 个低 tIoU 漏检，20% 时少漏采 2 个却多 2 个低 tIoU 漏检。命中优势并不稳定转化为 TP。低预算仍需保留探索。

## 5 · 下一步决策

在本视频 40% 预算下，优先验证**向已发现的 Walking 候选邻窗扩展**。B5 已观察全部事件，继续广泛探索没有新增真值可命中。固定 48 窗，用早期候选信号触发少量邻窗替换，与原选择配对比较，禁止用真值做决策。同时跟踪 FN1、FN3、FP-B、FP-D 和竞争变化，防止牺牲短事件或产生更长的粘连预测。该建议尚未经实验验证。

单独核验可疑预测也很重要，尤其是净增最多的 D 类。先按人工复核清单区分漏标、边界和误分类，再决定是否调整行为模型。对完整观察仍竞争的场景优先核查事件分段与后处理。仅有时间缓存不能确认个体身份、跟踪切换或分类混淆。需在其他录像重复验证后才能判断策略是否稳定，本轮没有人工补标或改动模型。

## 6 · 可追溯性

从原消融 selected_windows 取 walking 子集，Top-K 对应 w/o-Submodular。复用 Full Scan 的 7845 条时序调用记录，按入选 window_id 筛选 Walking，连续观测段内间隔 ≤40 ms 合并，禁止跨空白。按 tIoU ≥0.10 最大化一对一匹配数，再最大化总 tIoU。逐一核对 13 个方法预算组合、169 条真值评价与 288 个场景区间，均与归档一致。覆盖取已选时间窗并集与真值交集，不代表每帧均有有效跟踪。未重新解码或推理。

scene_audit.csv 包含每个场景与来源窗口，scene_id 仅在方法及预算内唯一。manual_review_candidates.csv 按 FP/FN 分列候选，前后各留 3 秒，上限 600 秒，复核栏为空。时间单位为原片相对秒。完整数据依赖本地历史缓存，未随本次发布复制。输入文件 SHA-256 如下。

- experiments/tes_sampler_b5_final_ablation/selected_windows.csv  `d3965eb02ccd6975efa49e3f50ccac981fcb8997afe89d80b707479d40bf2f45`
- experiments/tes_sampler_b5_final_ablation/predicted_events.csv  `27ab2243d8fa2a4ac27a01d97fd7a4cbe6b5e248b6ed66c637600a41f5e833ba`
- experiments/tes_sampler_b5_final_ablation/event_matching_details.csv  `c4a34fd060927f6aaee9160070c2d7803fe1adefa10e16f4b6fa2563875acbaa`
- experiments/tes_sampler_b5_final_ablation/end_to_end_metrics.csv  `ea226906d4091e2b136f3189b4d61037c4b2d1a3bc49ae59161dfff320135a8d`
- experiments/september_pilot/event_evaluation_7/event_coverage_results.csv  `2e02d79b6cab99bdaee37443678b3040759be99f7059bda3e867242d6f3c8ff8`
- experiments/tes_sampler_behavior_integration/full_scan_predictions.csv  `21774c225f0690336d57401ea945925bb8eefaefe7b4defdc1149bf66c286104`
