# TES-Sampler V0 单录像资源验收

**状态：单录像特征提取成功，在资源门槛处暂停。** 已按正式进度筛出 7 条完整录像，确认 110 条确定事件和 1 条 uncertain。当前 clip_window_scores.csv 只含 D01_20260913072532 的 120 个窗口，不用于七录像指标。保留原标注和历史结果。未训练、未提取光流、未重新计算运动特征。

## 已验证

原有 PyTorch 2.8.0+cu128、torchvision 0.23.0、PyAV 17.1.0 与本机已有 OpenAI CLIP 包可以配合 RTX 5060 Laptop GPU 使用。原缓存归档损坏。单独下载官方 ViT-B/32，并验证 SHA-256，复用本机分词器与包，没有安装新依赖。硬件内存约 15.71 GiB，GPU 显存 8151 MiB。评分配置与提示词在读取新结果前固定，见 design.md、config.json、clip_prompts.json。

以真实 PTS 顺序解码 14,972 帧，从中提取 360 张代表画面。窗口均有三个真实特征，最大定位误差 0.064 秒，记录的解码错误为零。clip_window_scores.csv 保存原始窗口平均余弦相似度，pilot_pts.csv 保存逐样本目标与实际时间。已验证特征有限、512 维、单位范数。权重、原片与 NPZ 留在本机。策略单元测试覆盖七个查询、四档预算、确定性、去重及缺失值处理。

|实测项目|结果|
|---|---:|
|模型初始化 / 文本推理|1.97 / 0.42 秒|
|解码 / 图像预处理 / GPU 图像推理|87.79 / 12.50 / 2.07 秒|
|单视频特征提取墙钟 / 本次会话|104.67 / 107.47 秒|
|进程峰值工作集 / PyTorch GPU 峰值分配|约 1.90 GiB / 384.33 MiB|
|新权重 / 首条特征缓存|353,976,522 字节 / 约 0.63 MiB|
|会话前 / 后 C 盘可用字节|23,059,509,248 / 19,759,009,792|

会话内 C 盘净减少 3.07 GiB，已写出的权重、代码与缓存本身远小于 1 GB。分页文件同期更新，无法量化其贡献。C 盘仍有 18.40 GiB 可用，因整盘净变化超过实验的新增空间目标，暂缓其余 6 条。此处的时间不包含权重下载；单视频墙钟包含解码、预处理、推理及缓存写入。历史运动基线的计算成本保存在 september_pilot/results/experiment_log.json，不能将 CLIP 的观察成本视为零。

## 复现入口

在仓库根目录使用已有 PyTorch、OpenAI CLIP、torchvision、PyAV、Pillow、pandas、numpy、psutil、matplotlib 环境。results 使用九月成果，annotations 指向正式两张标注表所在目录，weights 指向已校验的官方文件。脱敏清单需额外传 --video-root 让程序按文件名找到原始录像。clip 包在另一个兼容的本机 site-packages 中时传 --clip-site。所有写入位置应选在 C 盘。不要将论文行为标注用于挑选代表帧。

~~~powershell
$d = 'experiments/tes_sampler_v0'
python -B "$d/test_policy.py"
python -B "$d/extract.py" --pilot --weights "<ViT-B-32.pt>" --results experiments/september_pilot/results --annotations "<正式标注目录>" --cache "<本地缓存目录>" --video-root "<原始录像根目录>"
~~~

资源批准后，移除 --pilot 以复用首条缓存并提取其余六条；之后才运行评价命令。evaluate_v0.py 要求 840 个窗口全部齐备，再执行逐查询评价、消融与旧基线回归校验。本次未产生七视频指标，无法据此判断 CLIP 的语义收益、V0 的优劣、共同漏检或新增成本是否值得。
    
~~~powershell
python -B "$d/evaluate_v0.py" --results experiments/september_pilot/results --annotations "<正式标注目录>" --reference experiments/september_pilot/event_evaluation_7
~~~
