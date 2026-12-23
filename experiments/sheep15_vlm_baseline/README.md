# Sheep15 通用视觉大模型直接监控基线（VLM Baseline）

本目录为 `experiments/sheep15_vlm_baseline`，对应任务：不使用 RT-DETR、ByteTrack、RA-TMFNet 等专用模型及智能体规划，仅调用通用多模态大模型直接理解 Sheep15 监控视频，完成采食、站立、行走、躺卧四类行为的有无、计数与时间定位任务，并与既有智能体冻结结果对照。

> 目录位置说明：仓库 `E:\djq\ActivityAnalyzer-september-pilot\experiments\sheep15_vlm_baseline` 是指向本工作区 `C:\Users\Administrator\WorkBuddy\2026-12-23-11-48-09\experiments\sheep15_vlm_baseline` 的 NTFS 目录联接（E 盘剩余空间不足 1 GB，视频帧缓存与原始日志存放在 C 盘工作区）。通过仓库路径访问到的内容与工作区一致。

## 1. 目录结构

| 路径 | 内容 |
|---|---|
| `config.json` | 冻结配置：模型名、帧率、分辨率、提示词版本、预算、并发数 |
| `code/common.py` | 数据加载、有效窗/真值规则、区间匹配工具 |
| `code/extract_frames.py` | 逐窗抽帧（0.5/2.5/4.5 s），1280×720 JPEG，叠加 ROI 多边形 |
| `code/run_vlm.py` | 可续跑的 VLM 请求执行器（8 并发、重试、逐次尝试记录） |
| `code/vlm_parse.py` | 容错 JSON/键值解析器 |
| `code/evaluate.py` | 有无/计数/定位评分、汇总、既有智能体对照 |
| `code/analyze.py` | 按类别/机位/视频分解，案例表与成本汇总 |
| `code/consistency.py` | VLM 预测与既有专用模型全扫描预测的一致性（有无/计数） |
| `code/audit.py` | 输入哈希、窗口有效性、选窗完整性、抽帧时间戳核验 |
| `reference/remote_workstation_formal/` | 只读下载的远程正式实验文件（协议、选窗表 sampling.csv、既有结果 recognition.csv 等） |
| `results/vlm_responses.jsonl` | 每次 VLM 请求的原始回答、用量、耗时、解析结果（含失败） |
| `results/summary.csv` | 各方法×预算汇总指标 |
| `results/per_task_scores.csv` | 逐查询×任务评分明细 |
| `results/predictions.csv` | 逐查询最终预测（是否发生、事件区间、计数） |
| `results/efficiency.csv` | 各方法×预算真实输入窗数、帧数、调用数、Token、耗时 |
| `results/existing_agent_summary.csv` | 既有智能体在相同视频集合上的冻结结果汇总 |
| `results/consistency_vs_fullscan.csv` | VLM 与 Existing-Full 的一致性（全扫描为参照预测，非真值） |
| `results/by_class.csv` / `by_camera.csv` / `per_video_class.csv` | 分类别、机位、逐视频分解 |
| `results/cases.csv` | 正确、错误、拒答案例清单 |
| `results/pilot/` | 3 段试跑视频的独立评分表 |
| `pilot_report.md` | 试跑报告与费用估算 |
| `report.md` | 中文正式实验报告 |
| `logs/vlm_attempts.jsonl` | 每次 HTTP 尝试（含失败原因） |
| `logs/pilot_run.log`、`logs/full_run.log` | 运行日志 |
| `frame_cache/` | 抽帧缓存（5394 张 JPEG + frame_meta.csv，体积较大，不属于仓库提交内容） |

## 2. 数据与冻结参考

- 输入视频与标注固定为 `D:\djq\video`：15 个 MP4 与 `sheep_project(16).json`。JSON SHA-256 = `a31881422523cd24efc3757e841f8474fbfe624c664f0d05beb37dfbffbf584a`，与 `Sheep15_Workstation.md` 参考值一致。
- 本地 `E:\djq\ActivityAnalyzer-september-pilot` 工作区（分支 `repair/teg-runtime-1214`，HEAD `fd658f7`）中不含 `experiments/sheep15_workstation_formal` 与 `experiments/sheep15_laptop`。所需协议、选窗表、既有结果从公开仓库 `djq777x/ActivityAnalyzer` 的 `september-pilot` 分支只读下载到 `reference/remote_workstation_formal/`，未修改任何既有文件或视觉模型。
- 有效窗：`windows.csv` 给出 1800 窗中 1798 窗有效；`D15_20260912184209` 第 90、91 窗无效。按冻结规则排除与无效窗相交的事件后，236 条事件剩下 233 条；四类可评事件为采食 13、站立 24、行走 141、躺卧 5（共 183 条）。
- 选窗来源：`sampling.csv` 的 `Uniform` 与 `TES-V2` 行（seed=0），按 video/task/k 直接取 `ids`，不经任何人工标注重新选窗，也未使用专用视觉模型输出。Uniform 同一 video/k 在四个类别上窗集合完全相同。

## 3. VLM 调用协议

- 服务：WorkBuddy 会话内置本地 VLM 代理，环境变量 `WORKBUDDY_VLM_CHAT_URL`（本机 127.0.0.1）、`WORKBUDDY_VLM_AUTH_TOKEN`、`WORKBUDDY_VLM_CONTEXT`、`WORKBUDDY_VLM_MODEL=kinfra-office-agent`。脚本不保存这些值。
- 请求：OpenAI 风格 `messages[].content` 混合 `text` 与 `image_url`（JPEG data URI），SSE 流式返回；`temperature=0`，`max_tokens=500`，`enable_thinking=false`。响应 `model` 字段为 `kinfra-office-agent`；代理未暴露更细版本、参数或单价。
- 图像输入：每 5 秒有效窗取 0.5、2.5、4.5 秒三帧，从 2560×1440 原帧缩至 1280×720，JPEG 质量 85，在原图上叠加红色 ROI 多边形线（3 px）。真实采样率 3 帧/5 秒 = 0.6 fps。每 30 秒（6 窗）为一块，Dense 每块 18 帧；稀疏方法只放所选窗的帧。
- 提示词：统一使用任务书给出的中文提示词原文，再附目标行为、观察窗口列表、ROI 说明和固定 JSON 字段说明；每块、每行为单独一次请求。未向模型提供任何事件标签、计数或真值。
- 解析：原始文本全文落盘；解析器容忍 JSON 键名/结构变体、检测式返回和键值文本。无法解析且无明确拒答语义时按“证据不足/拒答”计入覆盖率，不补答。
- 汇总：对每块响应，优先用“证据时间戳”映射到实际观察的 5 秒窗；没有证据时间戳时用“事件起止时间”与已观察窗求交。所有阳性窗口合并为连续区间（相接即合并，不跨越未观察窗）；有无=是否出现阳性窗，计数=合并后的区间段数，定位=这些 5 秒粒度区间。若所有调用块均明确回答“否”则判“否”，否则无阳性时判“证据不足”。

## 4. 复现命令

环境：`D:\conda\envs\rtdetr\python.exe`（Python 3.10.20，opencv-python 4.11.0，numpy 2.2.5，pandas 2.3.3，scipy 1.15.3，requests 2.31.0，Pillow 12.1.1）。在本目录下执行：

```bash
# 1) 输入、选窗与抽帧核验
python code/audit.py

# 2) 抽帧（全部 15 段；可指定视频名；已有 meta 的视频自动跳过）
python code/extract_frames.py

# 3) VLM 推理（可续跑，按 id 跳过已完成请求；先试跑，再全量）
python code/run_vlm.py --videos D01_20260910222021 D02_20260910185824 D16_20260910195858 --workers 8
python code/run_vlm.py --workers 8

# 4) 评分与汇总（试跑用单独 tag；全量不带 --videos）
python code/evaluate.py --videos D01_20260910222021 D02_20260910185824 D16_20260910195858 --tag pilot
python code/evaluate.py
python code/analyze.py --dir results
python code/consistency.py

# 5) 生成报告
python code/make_report.py
```

注意：`run_vlm.py` 需要由 WorkBuddy 会话注入的 `WORKBUDDY_VLM_*` 环境变量；在会话外复现时需自行提供等价的本机代理凭据，不得写入代码或仓库。

## 5. 结果口径

- 有无：Accuracy、Precision、Recall、F1 按强制二分类计算（拒答计为错误）；另报回答覆盖率、拒答率、已回答准确率、总体正确完成率。
- 计数：MAE、RMSE、精确率，以及过计/少计查询数；真实值按场景事件数（排除触及无效窗的事件）。
- 定位：预测区间与真值区间一对一最大基数匹配，交并比阈值 0.1/0.3/0.5；微平均 F1 = 2ΣTP / (Σ预测段数 + Σ真值段数)；持续时长误差为每查询预测总时长与真值总时长绝对差。
- 效率：真实分析窗口数、输入帧数、API 请求数、HTTP 尝试次数、输入/输出 Token、单请求延迟之和（串行等效）与 8 并发墙钟；费用字段代理未提供。既有智能体的在线耗时参考 `reference/remote_workstation_formal/online_summary.csv`（20% 预算、n=2、RTX 3060 Ti，仅作数量级参照）。
- 一致性：`results/consistency_vs_fullscan.csv` 仅在 VLM 已回答查询上比较 VLM 与 Existing-Full 的有无一致率、Cohen's κ 和计数差异；全扫描是参照预测而非真值，冻结表无区间级预测，故不计算区间重叠。
