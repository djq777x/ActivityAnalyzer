# Sheep15 V4A Real

[实验报告](FINAL_REPORT.md) · [真实汇总](summary/results.csv) · [机位配对](summary/paired.csv) · [在线核验](summary/online.csv)

固定源为 djq777x/ActivityAnalyzer 的 experiments/sheep-task-v4a，提交 b760919a3e6c38f3f21d45e1bbc6a147e04ee4a2，树 109e9f183fe43186e2d9c0a2fba43dc5c8ffadd8。本地同树快照提交为 9c449d4，历史差异由上轮公开与本地快照分离造成。仅导入该版本的纯策略 policy.py。禁止调用历史混合入口。压缩明细与 GPU 日志仅在授权工位保存。

## 运行

在本分支新工作树的 experiments/sheep_v4a_real 目录，用已有 Windows Python 3.10、CUDA 12.1 环境运行。requirements.txt 列出关键版本，GPU 另需原工位 RT-DETR、ByteTrack、RA-TMFNet、CLIP、FFmpeg 及其已有依赖和冻结权重。无需联网。先设置以下环境变量。

- SHEEP_SRC 指向具有 local 缓存的 sheep15_workstation_formal，保留同级 sheep15_laptop。
- SHEEP_DATA 指向原片及项目 JSON 根目录，SHEEP_AGENT 指向工位视觉智能体工程。
- SHEEP_V4A 指向上一轮有 private 及 frozen.json 的 sheep_task_v4a 目录。需要可信的 inputs.pkl、observed.pkl、inventory.csv、queries.jsonl、gold.jsonl、fixed{10,20,40}.csv.gz。原片、历史预测和模型必须匹配。只在隔离评分进程读取参考答案。score_setup.py 依据历史指纹从项目文件仅导出 ROI，供 GPU 调用。
- CHECK_CSV 指向 Sheep15_V4A_Real_Check.csv，文件 SHA-256 为 fce9e604595ecd7fa07af9a7900625109188d939a98fbf9ced6a4bd98b2ba00c。
- 可选 AUTHORIZED_LOCAL_MODEL 仅限在本机回环服务中已授权的本地通用模型标识，禁止外部转发。本次没有可用模型。评估模型前核实本地服务和模型版本，将其固定在独立复现实验中。

```powershell
python -B -X utf8 run.py
# 仅复现实测缓存对照时，在另一个干净目录执行
python -B -X utf8 run.py --offline
```

所有阶段用独立子进程。先核验来源、真实轨迹与参考，再由 observe.py 从合法窗口逐次取证，score.py 分离打分和开发机位校准，summarize.py 复核附件，gpu_queue.py 加载原模型，verify.py 只在收齐结果后对账，finish.py 画图。工位本次另行并行调度 GPU 与离线计算。原视觉工程不改动，gpu.py 仅从既有源码提取指定函数，绕开历史标注模块，输出改写到本次 private。线上复算仅抽样。缺授权数据时无法由公开仓库独立重放。

## 文件约定

- summary/results.csv 与 by_camera.csv 的 full 表示按对应预算用满，stop 表示基于同轨迹的 B 置信度截断。非 B 指标只读原七策略 full 行。B 是阳性命中，Bneg 是阴性误返回，bal 是探索性等权参考分。posN、negN 为去重基本组。trials、stopped、failed 按三种子累计。early 和 avoidable 为机位等权，failure_per_all 与 failure_per_stop 为原始总次数比值。disabled 折回到用满，enabled 列给出启用比例。无调用的模型成本列为零，不能理解为有成功结果。
- A 的阴性误报与 Bneg 使用同一返回条件。C、bias 单位为百分点。Closs 是含拒答的 0–1 损失。D 为峰集合完全一致，peak 为明显峰命中，false_peak 为无峰误报，macro 为趋势三类 Macro-F1。constant.csv 的 flat 为始终无峰正确率，still_acc 为始终接近的趋势准确率。
- paired.csv 对应 x 减 y，stop-full 为同策略提前停止减用满，common 为两方法共同可答的 C。胜平负方向按指标，成本与错误越低越好。common.csv 为全部七个固定策略共同可答的子集。selection 为另五机位选法，selection_by_camera 记录选择。reference_check 以附件单位列最大舍入差。
- 本地 private/paths*.pkl.gz 按基本组、种子、方法存每步返回及累计成本；scores*.csv.gz 为评分明细；window_audit.csv、sample.csv、check_*.json 为核查材料，online_*.json 为独立解码推理轨迹。本地时间、逐题结果、视频、权重及输入缓存不得分享。执行记录见 [TESTS.md](TESTS.md)。
