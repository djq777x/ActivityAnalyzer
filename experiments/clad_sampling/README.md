# CLAD · Windows 本地 TES-Sampler

[完整报告](results/CLAD完整实验报告.md) · [主表](results/main_results.csv) · [次模消融](results/ablation_results.csv) · [分片](results/per_video_results.csv) · [类别](results/per_class_results.csv)

## 环境与执行

在本目录使用 Windows 11、Python 3.11.7、支持 sm_120 的 PyTorch 2.8.0+cu128 与 torchvision 0.23.0+cu128。复用已安装的 CUDA 环境。完整版本见 requirements.txt。此机在独立 modules 目录仅补装 av、openai-clip 和 ftfy。需要时可在独立环境内用 python -m pip install -r requirements.txt 补齐依赖。使用短 TEMP 路径以免在 Windows 构建 wheel 时路径过长。

在新的工作副本运行以下命令。会更新当前副本的 results，包括自动生成的报告，保留已提交的中文分析请使用独立副本。初始下载约 57 MB 数据，缺权重时另下载约 354 MB。保留至少 7 GB 空间。

```powershell
python -Bu reproduce.py
```

可选环境变量 CLAD_ROOT，默认 C:/CLAD_Experiment。TEG_CLIP 可指定既有 ViT-B-32.pt。校验代码和权重 SHA256 见 reproduce.py 和 clip.json。使用 PyAV 直接读取流信息，单次顺序解码并校验逐帧时间戳。已校验的映射在 alignment.csv，分段特例见 audit.py。选窗缓存不读事件。修改预处理实现需更新 audit.py 中的 win01 缓存版本或更换 CLAD_ROOT。

## 数据与版本

[利兹大学数据页](https://archive.researchdata.leeds.ac.uk/254/) 和 [论文](https://arxiv.org/abs/1709.03456)。只取以下文件，解压前验证 SHA256 与 ZIP CRC。

| 文件 | SHA256 |
|---|---|
| [视频](https://archive.researchdata.leeds.ac.uk/254/2/videos.zip) | 71fdb6c614ecc4ad4afac10a55e1530cd3534011a571d3a5489897b0bd5312ce |
| [标注](https://archive.researchdata.leeds.ac.uk/254/1/annotations.zip) | 4df8e9dd3df2a6a4abe13cbce524c2322de69bf81b55dc3549fa72ff3e5edc35 |

源版本 26c2b88d3e7dc25e6628256c4e63a5885acabf56。保留数学模块、全局运动、Planner 和两份原配置的同版本副本。迁移对照为 experiments/teg_plannet_formal/src/formal_env.py 中 P0–P3。anchor_checks.csv 每个视频按三段各取一帧，记录人工核对时的候选标签，标签本身不代表逐帧验证真值。时轴参数由数据实测获得，无需自行制造 verified_timeline.csv。

包内不含视频、原始标注包、任何权重、特征向量、环境或密钥。详细原始行与否定查询可由脚本在本地重建。按文件名排序前五片用于预实验并纳入正式测试，未据结果调参。原始运行在解码和计算运动的同时检查映射，五片之后等待余下时间轴核对完毕再继续。重现时使用固定映射及摘要检查，无需暂停。
