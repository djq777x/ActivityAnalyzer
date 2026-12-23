# Sheep15 工位实验复现

先读 [中文报告](report.md)。实验目录为 experiments/sheep15_workstation_formal。仓库基线为 protocol.json 的 base，需同时保留同级目录 sheep15_laptop、teg_plannet_formal 和配套私有视觉工程。本目录不包含视频、图片、标注工程、权重、精细库、训练检查点及其他本机路径。仅复核公开明细无需原片。

## 用已发布的明细复核

在结果目录使用 Python 3.10、pandas、NumPy 和 Matplotlib。先复制到独立工作目录，避免覆盖已归档的统计输出。

```cmd
python -B -X utf8 plots.py
python -B -X utf8 deliver.py
```

deliver.py 从逐窗、逐题与逐动作表重新计算主指标，检查有效范围和匹配关系，生成完成状态表、带在线进度的 report.md、含 SHA256SUMS.txt 的 Sheep15_Workstation_results.zip。findings.md 为本次实测写成的固定离线报告，换数据应重写。摘要表空格表示无定义或不适用。在线五方法尚不齐全时只列原始测量。

## 从原片执行

使用 versions.json 中的 Windows 环境和已安装的定制视觉工程。外部变量 SHEEP_DATA 指向含视频和唯一 project JSON 的文件夹，SHEEP_AGENT 指向含 live_tool.py 的智能体，PYTHONPATH 包含配套研究库 experiments/teg_plannet_formal/src。用该智能体已有 config/teg.json 配置 research、model_root、det、behavior、clip、ffmpeg；同目录需 ffprobe.exe，CLIP 所在目录需 deps。模型源文件、统计量、视频、ROI 和冻结脚本对应 fingerprint.json、source_mapping.csv。注意 Windows 换行，上一版的依赖和本目录的源码按指纹校验。不要修改权重或原数据来绕过校验。

以下命令使用已有环境变量及激活后的 Python。新复现应在单独副本中运行，避免写回发布表。不同数据、协议、代码或配置使用新目录，不复用 local。出现指纹报错先检查源文件、解码工具和换行。长任务逐窗、逐片、逐折或逐题断点保存。只在上次进程已结束时续跑同一阶段。

```cmd
set MKL_THREADING_LAYER=SEQUENTIAL
python -B -u -X utf8 pipeline.py --offline
python -B -u -X utf8 online.py --pilot
python -B -u -X utf8 shared.py
python -B -X utf8 plots.py
python -B -X utf8 deliver.py
```

pipeline.py 不传参数会做离线流程和首批在线。--wait 仅用于已在另一进程建库且其余前置阶段完成的情况。online.py --pilot 每机位字典序第一片，Walking 有无，K=24，种子 42。online.py 不传参数按 K=24、12、48 跑 2700 个组合，跳过 local 中已完成的同配置请求。一次单卡全量开销很大。shared.py 单独做三问题共享预处理和暖启动复测。请依次执行以免影响单卡计时。全量单题测速续跑命令如下。

```cmd
python -B -u -X utf8 online.py
python -B -X utf8 plots.py
python -B -X utf8 deliver.py
```

## 入口和复核索引

- verify_pts.py、audit.py、checks.py 校验映射、PTS、模型与缓存。cheap.py 重提低成本特征。sample.py 调用冻结 V2，并在不读事件的选窗阶段结束后计算覆盖。sampling.csv 每条是一种选窗方案，kg 是首批均匀窗数，added 为后续新增命中，p10/p30/p50 是达到持续时长门槛的条数。ratio_ablation.csv 汇总的 coverage 是逐事件覆盖比例之和，除 events 得宏平均。adjacent 为相邻选窗对数。
- vision.py 在独立窗内运行冻结视觉链，local 下保留原始预测、PTS 和四类概率。environment.py 的 Env 只通过查询接口看已选窗。recognition.csv 是静态逐题结果。Full 同一全扫描参考在各预算重复列出，不重复累计。failure_cases.csv 是逐事件证据可达性，不表示个体级正确。
- learn_sheep.py 在训练机位生成监督并标准化，检查点 local/机位_种子_变体.pt 含 state 和 stats。replay.py 先调验证机位的停止阈值再计算测试结果。results.py 汇总，diagnostics.py 做干预和机位配对，boundary.py 做单独的边界敏感性检查，value_audit.py 事后重建三步分支。停止主表筛 variant=A2、init=TES、tes=True、scope=all、tol=0.03。raw_replay.csv.gz 是所有停止与消融逐题记录，按实际窗数乘 5 得秒数。decision_trace.csv.gz 记录主方法用满轨迹，before_stop 标记 S7 实际执行前缀。完整 I 标签以 counterfactuals.csv.gz 的 i_true 和 rig_all_steps.csv 为准，rig_metrics.csv 为首末轮 I 的初版诊断。
- 特征顺序见 Env.encode。31 维状态依次为三任务、四目标独热，已见比例、剩余比例、上限比例、预测段数/8、占用与最长段比例、最大置信、是否命中、观测块数/120、边界段数/8、未见比例、平均位置，再对语义、全局运动、融合分各取未见均值/最大值/标准差及已见均值。空命中置信与最长段填 0。13 维动作依次为探索、紧贴边界、语义、全局、局部、融合、位置、最近距离、左右已见、边际增益、置信、距上次位置。位置距离均除 120。动作是否紧贴用严格时刻相等编码，不等同于候选来源。
- 计数/定位衡量场景段数。tp_f、tp30_f、tp50_f 为微平均定位 F1；success / tsr 为强制达标，extra / rescued 为与用满配对的新增失败/挽回，early_wrong 为早停内未达标比例。limited / insufficient 表示潜在收益不足或证据不足，均不表示已完成。bridge5、bridge10 仅把允许范围内完全未观察的空档当作推断连续，按验证机位选用，主表不拼接。
- online_timing.csv 由独立任务生成。online_verified.csv 比对冻结历史选窗顺序及同窗输出。completion_matrix.csv 的 pending 项属于未测，禁止填零。online_shared.csv 只在多题补测完成后出现。图表 PNG 与矢量 PDF 均由 plots.py 绘制。

