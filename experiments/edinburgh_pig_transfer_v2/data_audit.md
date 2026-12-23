# 数据来源和时间轴核验

## 原始视频与人工标注

在 7 个标注目录日期组中发现 12 段有效视频，按 times.txt 实际覆盖 9 个采集日期。每段 color.mp4 与 depth.mp4 均实际解码出 1800 帧，且 times.txt 包含 1800 个严格递增的采集时间戳。彩色封装平均帧率为 30 fps，采集首末跨度为 297.8–304.2 秒。最大连续时间间隔按片为 0.174–0.260 秒。事件和 5 秒窗均须使用采集时间。官方人工 JSON 的 frameNumber 乘 3 映射原视频帧，审计逐项检查了索引范围。JSON 记录可省掉连续无变化帧。CSV 汇总的是可见且标为真值的原始记录数。

四项候选任务的可见标注记录数为 walk 2736、standing 1812、eat 980、lying 601。保留 sleep、investigating、drink 等原始类别，不把它们并入四类。所有记录数与视频及原日期独立列出。尺度和标签定义见 [官方数据页](https://homepages.inf.ed.ac.uk/rbf/PIGDATA/)。

## 自动预测的身份匹配

用 JSON 内的原录制会话和六位片段号联合匹配归档成员，用 times.txt 记录采集日期和帧时间。会话标识含录制过程的起始日期，其日期和采集日期可能不相同。以片段号单独连接同名文件会产生伪匹配。

目标证据必须出现对应预测文件，再逐项核对预测帧索引、基数、时间和对齐。预测轨迹每条记录不带绝对采集时间戳时，必须先建立源视频身份，再通过原帧索引连接 times.txt，并用抽查的画面、边框及地址复核。文件只包含目标检测框或邻片预测时，不能生成该片行为输入。

## 可行替代工具

- 首选向数据作者获取这 12 段的原版自动预测、逐片清单或可直接运行的官方模型。依照同样的会话与帧时间校验恢复实验。已发表论文说明原管线使用标注序列做检测和分类的训练、验证。若重获官方预测，需核对工具训练重叠，分别陈述规划器跨畜种迁移和行为工具独立评价。[官方归档](https://homepages.inf.ed.ac.uk/rbf/PIGDATA/) · [原论文](https://www.scitepress.org/PublishedPapers/2021/102884/)
- BehaviorLens 仓库提供公开可见的现成行为权重，标签涵盖吃、卧、走，但缺站立。发布者说明使用另一个猪舍的图像集，尚无可核验的 Edinburgh 适用性或完整训练来源。本轮可列为独立三类候选，需先确认工具许可和数据血缘，再做真实小样本识别验收。若采用，须将三类探索性任务与正式四类结果区分。[权重](https://github.com/MuhammmadUsmanz/Pig-Behavior-Recognition/blob/main/best.pt) · [类别配置](https://github.com/MuhammmadUsmanz/Pig-Behavior-Recognition/blob/main/data.yaml)
- 第三方 Pig-Behavior-Detection 提供检测及姿态资产，其 README 明列 Edinburgh 前 7 个目标片段用于训练、余 5 个用于验证。整套 12 片评估会纳入工具已用的片段。若改变实验口径，应预先定义独立视频或承认工具已用标注的局限。[项目训练划分](https://github.com/Priyanshu9898/Pig-Behavior-Detection#-dataset)
- HZAU 的行为与追踪资源覆盖站、卧、采食等，公开说明的五类缺行走，未核实可直接取得的对应权重。[项目说明](https://github.com/HaiyanWang-lab/pig-behaviour-monitoring)
