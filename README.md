# ActivityAnalyzer

独立、无训练的连续监控视频运动分析命令行项目。运动评分和启发式状态不是行为类别或人工真值。已按最新要求取消 Streamlit、Web 和人工审核管理界面。

## 环境与启动

项目：E:\djq\ActivityAnalyzer。Python 3.10+，使用项目内 .venv，原有模型环境不作修改。

已配置的电脑可直接在此目录打开终端：

~~~bat
run.bat index --root E:\djq\JIANKONG
run.bat analyze --video E:\djq\JIANKONG\D01_20260625201121.mp4 --config configs\june_real.json --limit-seconds 60
run.bat analyze --video E:\djq\JIANKONG\D01_20260625201121.mp4 --config configs\june_real.json --limit-seconds 600
run.bat analyze --video E:\djq\JIANKONG\D01_20260625201121.mp4 --config configs\june_real.json
~~~

也可直接调用 .venv\Scripts\python.exe main.py。首次配置双击 setup.bat；默认使用 py -3.10，如不存在，先设置 PYTHON_EXE 为可用 Python 3.10+ 完整路径。已有 .venv 不重新创建。requirements-lock.txt 记录实际验证环境，迁移时可 pip install -r requirements-lock.txt。

## 方法与实验公平性

- Global：灰度、高斯滤波、亮度中位偏移补偿、运动像素比例和平均绝对差；保留未补偿原始值，光照及摄像头抖动仅作疑似干扰提示。
- Local：默认8×8，逐格运动像素占比、Top-3平均、最大值、方差、活跃格比例和空间分布。ROI 外格不参与分母。
- Optical flow：OpenCV Farneback，平均幅值、网格最大/Top-K、显著比例、方向分布及窗口内变化。独立计时，不预设其优越性。
- Fusion：各自归一化后加权；只是可解释基线，不是论文创新算法。src/activity_fusion.py 留有特征/采样策略协议。

所有方法共用同一采样时间轴、窗口和有效时长。B0为有效全范围参考，不运行行为识别；B1等间隔窗口，B2全局，B3局部，B4光流，B5融合。预算按去重区间时长计算，严格不超有效时长的5%、10%、20%、40%。离散窗口向下取整：例如60秒测试的5%预算仅3秒，无法容纳完整5秒窗口，因此选0个。不会为达到预算拆碎窗口或虚报覆盖。

原始评分各自以q05/q95归一化并截断；分位区间退化时退回min/max，常量评分归零。默认低/高分位为q30/q75，并处理并列值，避免常量场景全标高活跃。实际阈值写 normalization_thresholds.json。归一化使用整段视频，属于离线描述性分析，不是在线模型或测试集指标。不同实验范围的归一化值不可直接比较。

## 配置

configs/default.yaml 保存全部核心默认参数，JSON和YAML均支持；命令行指定配置覆盖默认值。视频目录、文件、摄像头、日期和画面内容不参与算法硬编码。实际分辨率按宽高上限等比缩小，不拉伸。要求观察频率高于真实平均帧率时记录 requested_observation_fps 并限制有效观察频率。

常用键：observation_fps,width,height,window_seconds,grid_rows,grid_cols,topk,motion_threshold,gaussian_kernel,methods,budgets,roi,q_low,q_high,normalization_quantiles,fusion_global_weight,fusion_local_weight,review_count,random_review_count,context_seconds,seed,export_clips,export_mode。

ROI 为归一化多边形，例如 [[0.1,0.2],[0.9,0.2],[0.9,0.9],[0.1,0.9]]。默认全图，会记录 full_frame。不同方法开关保留数据不足状态；局部和融合所需共享帧差另计耗时。

## 流式处理、进度与续跑

PyAV从实际PTS获取视频相对时间，以整数采样索引避免累加漂移。仅保留相邻图像及当前窗口样本；历史只保存特征，不保存所有帧。windows.jsonl 每5秒提交并刷新到磁盘。progress.json 和终端显示实际进度、耗时及按处理速度估算的剩余时间。导出阶段另显示片段进度。

~~~bat
run.bat control outputs\实验ID pause
run.bat control outputs\实验ID resume
run.bat control outputs\实验ID stop
run.bat resume outputs\实验ID
~~~

暂停/停止在窗口或片段边界生效。控制 resume 恢复暂停进程；命令 resume 重启已停止或失败实验。原始视频大小或mtime改变将拒绝续跑。文件锁防止重复写入，残缺末尾日志可恢复。解码异常、缺失PTS、非单调时间戳和采样缺口记录 logs/decode_events.jsonl；无效窗口仍保留于完整时间轴。

无索引 MPEG-PS（即使名为 .mp4）在续跑时预滚读取，避免快速seek丢帧。frame_counts 的 decoded_frames 包含预滚/预读及续跑重读；sampled_frames 包含预热帧；analyzed_frame_pairs 为实际进入统计的帧对数。

## 输出与待人工审核

每次实验使用时间戳+随机ID创建新目录，保留 config/video_info、源码哈希、完整窗口CSV、曲线/地图PNG、候选CSV、策略对比及交并比CSV、耗时CSV、审核候选/结果CSV、summary.json 和真实 experiment_report.md。失败输出不删除，请以 progress.state 与 export_status 判断完成情况。

A/B/C/D/E每类最多20个，RANDOM从完整时间轴无放回随机抽样，数量不足不填充。B 为全局低且局部高的重点假设检验线索。E 为同预算运动筛选方法的分歧。候选不是羊只事件真值。同一窗口可在不同审核类别出现；相同上下文可共用片段文件，审核记录各有唯一ID。

默认 export_mode=copy：按源关键帧压缩包无损重封装，原编码、分辨率保持；用源VCL载荷SHA256和输出PTS跨度验证实际起止。关键帧对齐会增加前置上下文，实际时间另记。exact_lossless 使用FFmpeg CRF0重编码做帧级裁剪，但磁盘成本高。仅导出视频轨，不复制音轨。export_preview 可额外输出有损小尺寸H264预览，默认关闭。

热力图表示窗口平均格点活跃度，叠加在窗口中点的代表帧上；色标按每个窗口自身最大值缩放，不能跨图凭颜色比较。热力图默认最大宽1280，其缩放不影响原视频片段。ROI 外区域不是目标运动证据。

review_results.csv 留空的字段供未来人工填写：真实目标运动、少数个体运动、明显行为变化、可确认行为类别、干扰、进一步分析价值及备注。不会自动写人工结论。片段上下文时长、重复引用总时长与预算选中时长是不同量，报告分开统计。

## 实验定位和限制

本次使用六月原始监控录像。用户说明该批数据曾用于RT-DETR与RA-TMFNet训练，因此仅作原型验证和探索性基线，不能当作最终论文独立测试。九月8机位数据到位后只需更新输入路径与配置；机位泛化及稀有事件结论仍需新数据验证。

运动变化可由阴影、红外模式、压缩噪声、水印或非目标活动引起；未做目标检测与身份追踪。全图基线及单个网格不能证明运动来自羊或少数个体。没有人工真值，不计算真实事件召回率、Precision、Recall、F1或行为识别准确率。不会训练或修改任何已有模型。

全局/局部/光流耗时为共享解码后的计算耗时，解码、归一化融合、候选筛选、导出另计。计时为单次本机实测，不是多轮统计显著性实验；父进程峰值内存是窗口边界抽样值，非操作系统精确峰值。

## 验证与参考

~~~bat
.venv\Scripts\python.exe -m pytest tests -q
~~~

测试覆盖合成静止/运动、光照、ROI、已知平移光流、预算尾窗/空集、归一化并列值、完整时间轴随机抽样、暂停与正常/异常断点恢复。合成数据位于tests/fixtures及outputs/synthetic，明确与真实结果分开。

时间戳依据：[PyAV时间文档](https://pyav.org/docs/stable/api/time.html)。光流采用OpenCV Farneback标准实现；代码和环境锁定文件共同用于复现。
