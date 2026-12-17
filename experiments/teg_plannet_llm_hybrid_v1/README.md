# TEG-PlanNet × Qwen V1 复现

用独立的 september-pilot 副本执行，基线为 670cb5c。专业模型、七折检查点、本地缓存、私有任务表和语言模型不随代码分发。运行目录为本文件所在目录。Python 3.10，torch 2.5.1+cu121，transformers 5.3.0，另需原正式实验环境的 numpy、scipy、pandas、opencv、matplotlib。Qwen 使用 ModelScope 的 Qwen/Qwen2.5-0.5B-Instruct，需原 tokenizer.json、tokenizer_config.json、config.json、model.safetensors。

```powershell
$env:ACTIVITY_LOCAL = 'E:\djq\ActivityAnalyzer-september-pilot'
$env:QWEN_DIR = Join-Path $env:TEMP 'tegq05'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$py = 'D:\conda\envs\rtdetr\python.exe'
& $py -B -X utf8 smoke.py
& $py -B -X utf8 agent_rollout.py
& $py -B -X utf8 evaluate.py
& $py -B -X utf8 position_control.py
& $py -B -X utf8 language_check.py
& $py -B -X utf8 figures.py
$env:TEG_AGENT = 'E:\djq\SheepVideoAgent_VideoBrain_TEG'
$env:TEG_D01 = 'D:\djq\9月\D01_20260913072532.mp4'
& $py -B -X utf8 online.py
```

ACTIVITY_LOCAL 指向原实验数据所在工程。实验代码依赖同一仓库的 formal、V1、V0 和采样模块。online.py 还需要现有智能体的 live_tool.py、seek.py、config/teg.json 和固化的视觉工具工程。本地 private.jsonl 逐任务追加，同一协议续跑时根据视频、任务、预算、策略跳过已完成项。修改协议须在新目录运行。各汇总脚本重新生成同名文件，请在独立副本复现。

## 实验接口

- experiment_config.json 记录此次固定协议。协议常量同时见代码，修改 JSON 单独一项不会自动重配流水线。
- llm_task_parser.py 以相机编码与相对时间规则提取槽位，Qwen 判断意图，agent_rollout.correct 校验明确关键词。任务列表由视频 ID 绑定录像，同一相机多段录像不通过自然语言自动消歧。
- llm_candidate_planner.py 用模型在 JSON 字段位置对 A–F 的下一 token logits 排序，取前三，第二次调用从三个理由中选择。JSON 容器由程序约束构造。无采样，不是开放文本 JSON 生成。异常重试一次，失败时 H5 取原首项、H6 使用完整菜单。池由 br.options 提供。低成本证据只向 Qwen 展示六个候选的 G 和 C，整段先验参与候选生成。固定预算不开放 STOP，探索性停止由网络原规则裁定。
- hybrid_decision_policy.py 载入真实检查点和 stats，网络一次评估六项，仅在保留集合内取最大值，其余价值供审计。固定预算 R、I 仅诊断。原视觉缓存由环境装入内存，决策函数只获得已揭示状态和低成本数组，未使用系统进程隔离。
- evaluate.py 独立读取私有真值，冻结轨迹后才执行六分支反事实。G_AE 与 spearman 仅对单步头计算，Spearman 忽略常量序列。risk_r 是按决策状态计算的 Pearson 相关。任务损失沿用 formal_env.loss。oracle_recall 表示候选中保留至少一个并列最佳，tie 表示六动作收益全相同。filter_gain 对照同状态全池网络，rerank_gain 对照模型首项。STOP 行的候选收益对应拟议动作，未执行。固定位置对照和轮换为事后诊断。
- 计时单位见列名。plan_ms 仅迭代决策，H0/H1/H7 没有此循环，H2 排程在循环外。rollout_s 含初始选窗、状态更新和回放，排除加载、解析、答案。prior_s 为历史先验成本，按任务独立运行分摊展示，不可重复相加当作本次耗时。detector_equiv、behavior_equiv 是缓存对应调用数。主实验答案从两条真实证据约束的表达择一，language_check.py 另测自由生成并保留本地审计，生成草稿不参与指标。

