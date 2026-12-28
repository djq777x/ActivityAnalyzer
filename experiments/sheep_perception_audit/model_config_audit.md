# 羊只行为分类配置复核

本次以原工程、冻结运行器、模型检查点和逐窗口概率为依据。文件指纹见 [model_fingerprint.json](summary/model_fingerprint.json)。原模型源码、参数、权重和视频均未修改。

| 环节 | 检查依据与实际执行规则 |
|---|---|
| 权重 | RT-DETR 的 best.pt 和 F_RA_TMFNet 的 best_model.pt、标准化文件与 V3 保存的 SHA-256 一致。live_tool.Visual 初始化时还会核对文件。分类检查点的 best_epoch 为 12，RGB、几何、运动、可靠性、GRU、时序注意力均启用。 |
| 类别 | 04_train_RA_TMFNet_ablation.py 第 52–63 行定义顺序，保存检查点时写入 classes。alignment.py 以 weights_only 读取实物，与训练定义和冻结推理器逐项核对。0 Feeding 对应采食 eating，1 Standing 对应 standing，2 Walking 对应 walking，3 Lying 对应 lying。未将 resting 归入卧躺。 |
| 检测 | 01_detect_track.py 第 120–129、1365–1415 行使用 ROI 外接矩形裁剪和多边形遮罩，再用 imgsz 640、置信度 0.30、IoU 参数 0.50 调用 RT-DETR。按裁剪偏移恢复原坐标。没有先跑整帧再过滤框的步骤。 |
| 跟踪 | bytetrack.yaml 高低阈值 0.5 / 0.1，新轨迹 0.6，buffer 30，匹配阈值 0.8。上游已滤去低分框。ultralytics/trackers/track.py 遇空框跳过 update，缺 ID 不写轨迹。run_behavior_frozen.py 每个 5 秒窗重建跟踪器。不同窗的同号 ID 不代表同一只羊。 |
| 时序 | 02_build_multimodal_features.py 第 118–131、325–483、1030–1200 行。Capture 声明 25 FPS，轨迹间隔超过 20 帧切段，按首帧相位每 5 帧抽一次，名义约 5 Hz。片段和 2 秒窗都至少 6 个观测点，降采样后跨度至少 1.8 秒，窗口内间隔不超过 20 帧，步长 1 秒。选择 8 个固定序列位置输入网络。8 个位置不等于 8 张互异图像。时序入口已用真实 PTS 重写 time_sec，但抽样和断点判断仍按帧号。 |
| 图像 | 03_label_behavior_windows.py 的 expand_bbox、resize_with_padding 及序列导出，04_train_RA_TMFNet_ablation.py 第 323–341 行，与 run_behavior_frozen.inference 对读。原框每边外扩 10% 并限界，补边到 224×224，JPEG 质量 90 编解码，BGR 转 RGB，缩放至 224，除 255，均值 0.485/0.456/0.406，标准差 0.229/0.224/0.225，按 CHW 与时序排列。 |
| 其他特征 | geometry、motion、q_rgb、q_geo、q_motion 使用原列顺序及 feature_standardization.json，scale_array 后 nan_to_num。 |
| 输出 | 严格加载权重，CUDA eval 和 inference_mode，最后维度 softmax，取 argmax 和最大概率。原始输出不加额外行为阈值。62,356 条概率和、最大概率、索引和类别均通过校验。高分不是人工确认。 |
| 场景 | 同一时刻可有多个片段，按类取时间并集。主分析使用 V4A 输入片段，窗首帧起点对齐窗左界。另复用原 policy.view 核对 V4A 保留段。D16 采食与站立在连接时用 0.45，起始时用 0.70，连接间隔参数 5 秒，行走连接间隔 3 秒、卧躺 0 秒且两者无迟滞门槛。只取真实支持区间并集计时，空档不计。 |

## 边界

以上检查支持当前配置与已保存流程匹配。训练集的个体姿态定义、原长片代理的逐帧对应和标注是否穷尽均无法仅靠指纹证明。原窗口间会重置跟踪，不能推断全程身份连续。轨迹总行数达到 6 是必要条件，单个 ID 经降采样后还可能无法成窗。
