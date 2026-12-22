# Sheep15 Laptop · 本地复跑

先读 [中文报告](Sheep15_正式实验报告.md)。这是原片采样层实验。未运行行为工具，不能把 decisions.csv 当作 A2 工具决策。输出目录独立于旧项目。录像、ROI 核查画面、原始 JSON、权重、模型缓存和含路径日志均不随包传递。

## 只复核结果

在解压目录运行 python -B validate.py。无需原片，可依据逐次动作、事件重叠明细重算总体命中数、时长覆盖和相邻率。通过时打印 PASS。results/frozen.json 是采样结束、载入评价标签之前写入的摘要。results/config.json 记录代码与配置版本。数据只有真实抽样，未做 W0。

## 复跑视频采样

用独立空目录解压此包，保留原结果快照。Windows 11，Python 3.11.7，FFmpeg 9.1 含 ffprobe、CUDA、scale_cuda。复用兼容 CUDA 的 PyTorch 和现有 OpenAI CLIP ViT-B/32。输入目录应为原始交接包，保留 check_inputs.py 和 sheep_project(16).json，源视频仍在 JSON 指定位置。下述 PowerShell 变量分别指向交接包、FFmpeg bin、已校验 CLIP 权重及隔离依赖目录。

```powershell
.\resume.ps1 -InputDir $InputDir -FFBin $FFBin -ClipWeight $ClipWeight -Modules $Modules
```

原片均由 0 秒起算。先在首片检查 10 秒。第一次实验已确认 D15_20260912184209 断档，复跑直接用 recover.py 对该片执行 CPU 解码并验证相同缺口，其他片使用 extract.py。缓存键包括程序、输入元信息、ROI、模型和运行配置。输入清单仅在 local_checks 中读取，不向采样器提供人工事件。切换源文件须新建目录重做验收。处理完成后自动运行选窗、评价、独立检查、成本统计和图表。报告是本次实测分析，代码不会自动改写它。设备、依赖及缓存条件变化可能引起耗时变化。

## 工位最小补件

1. 改进 RT-DETR 的原训练工程中与 best.pt 同版的 ultralytics 包，至少包含 nn/modules/head.py 中 RTDETRDecoder_AQQS、自定义依赖、注册和配置 cfg/models/rt-detr/rtdetr-p2-AQQS.yaml。建议直接复制该版源码目录和对应的依赖清单，不复制数据、runs 或环境。笔记本同名工程只有普通 RTDETRDecoder。检测检查点记录 sheep 单类、imgsz=640、Ultralytics 8.0.201。ByteTrack 源码与默认配置已经找到，需核实冻结协议是否有自定义配置。
2. 与 best_model.pt 配套的 RA-TMFNet 模型定义、RGB 裁剪归一化、轨迹几何、运动和可靠性特征代码、时序构造及类别配置。确切模块名需以工位入口 import 为准。权重本身未给出可验证的帧数、采样间隔、裁剪尺度与特征计算细节。不可猜测。两份现有权重指纹见 results/models.txt，只有不一致才需另取权重。
3. ActivityAnalyzer 的 experiments/tes_sampler_behavior_integration/run_behavior_frozen.py 和 inference_protocol.json，以及 experiments/tes_sampler_integration 中该入口实际引用的配置、工具模块和必要的模型清单。无需旧人工回放或旧 A2 权重。正式 expert.py 要求 runner 解码文本后 SHA256 为 c4eb199b6a37d32fe0251fb41ccccef8f83cc696328991380905c5abe6196ea1。仓库所核查分支中没有前述私有入口。

补齐后优先在本目录核对，三个参数依次为两份权重所在目录、包含 ultralytics 的工位工程根目录、ActivityAnalyzer 的 experiments 目录。

```powershell
python -B check_models.py --weights "$Weights" --detector "$Detector" --experiments "$Experiments"
```

该命令仅验证接口和文件，不会发起训练。待匹配的实际入口可用后，仍需在原始画面上验证一次前向、统一 ROI 和单窗独立跟踪，再建立真实精细预测库，执行六折监督、受限回放与在线复测。results/folds.csv 为未执行的固定计划。真实工具不支持的任务保持 NA。

## 记录说明

- results/window_check.csv 记录 1,800 窗的首末 PTS、最大间隔、帧数和状态。runtime.csv 为每段实际处理时间，efficiency.csv 为分组计时加总估算。
- cheap_scores.csv 是小型窗口运动与 CLIP 语义分数，不含原始图像向量。plans.csv 保存均匀预算、熵、JS、权重和有序选择列表。decisions.csv 为逐步排序与累计计费。
- per_video_task.csv、per_video.csv、by_class.csv、by_camera.csv、camera_class.csv 逐级汇总。ER、short_ER、duration_coverage、mean_fraction 分别表示触及召回、短事件召回、按持续时长加权的覆盖率和逐事件覆盖比例均值。precision 为目标时长并集占所选时间的比例。adjacency 为连续相邻窗口对数除以 K−1。
- mounting.csv、cases.csv 和 event_coverage.csv 为事后覆盖分析。工具没有运行，因此 recognition 为 not_run。缺失窗、边界事件和不可评分事件独立保存。
