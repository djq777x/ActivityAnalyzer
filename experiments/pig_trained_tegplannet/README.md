# PigBehavior-TEGPlanNet

以原始视频会话为划分单位的 Edinburgh Pig 监督感知训练和羊只规划器零样本迁移。仅决策网络跨畜种冻结。数据来自[爱丁堡大学官方说明](https://homepages.inf.ed.ac.uk/rbf/PIGDATA/)，全部片段在一个猪栏采集，个体可能重复。

## 从新目录复现

在仓库根目录下运行，使用 Windows、Python 3.10、PyTorch 2.5.1+cu121、Ultralytics 8.4.22 及与权重对应的 OpenAI CLIP。安装 numpy、pandas、opencv-python、scipy、PyYAML、Pillow、matplotlib 和 lap。新建 local，放入官方通用 yolov8n.pt 和原 Sheep15 D01_42_A2.pt。设置 CLIP_PATH 为本地 ViT-B-32.pt，EDINBURGH 指向包含日期目录的 annotated 根目录。仅加载可信权重。脚本校验三个权重的 SHA-256。切勿提交 local 目录。下面是 PowerShell 命令。

```powershell
$e='experiments/pig_trained_tegplannet'
$env:MKL_THREADING_LAYER='SEQUENTIAL'
$env:OMP_NUM_THREADS='1'
$env:YOLO_OFFLINE='true'
python "$e/prepare.py"
python "$e/alignment.py"
python "$e/train.py" smoke
python "$e/train.py" formal
python "$e/features.py"
python "$e/planner.py"
python "$e/validate.py" val
python "$e/validate.py" test
python "$e/replay_pig.py"
python "$e/online_pig.py"
python "$e/summarize.py"
```

使用干净副本以免覆盖历史表格。训练入口拒绝复用同名训练目录。after_train.py 是工位机自动化脚本，等待正式训练结束后执行后续步骤并逐阶段提交本地 Git。手工复现无需调用。部分第三方依赖在不同版本下可能改变推理结果。

## 数据和感知

- split.csv 使用 JSON 中的原始会话和片段号。11 月 5 日验证，12 月 2 日测试，其余训练。划分参考类别覆盖，未使用测试成绩。逐片验证 RGB 1800 帧、时间戳递增、8 个对象及每个标注时刻的完整性。时间以采集时钟为准。每 3 帧对应一个标注时刻，插值可见框并前向保持行为。训练每 6 帧，验证测试每 3 帧。导出 640×360 等比例图像。原始标签和样本数见 instances.csv。未混合睡眠与卧躺。
- train.py 使用 COCO 80 类通用模型初始化，按实际 16 类训练。前四类 eat、standing、walk、lying，其余按原始字符串排序，零训练样本类仍保留。框可视化仅存本地。AMP 用同款 YOLOv8n 的 FP32 与 FP16 有限值和平均差检查，避免调用本机不完整的 YOLO26 自检文件。试跑使用训练集前 4%，正式训练从通用权重重新开始。
- ByteTrack 每 5 秒重新初始化，全帧运行。置信度 0.25，NMS IoU 0.70，AP 保留到 0.001。原标注网格按 IoU 0.50 计算框匹配和局部 IDF1，行为类内匹配。AP 按置信度降序、101 点插值，mAP 只汇总四个目标类。混淆表含漏框、背景。事件为同一行为至少一只猪阳性的连续时间段，采用时间 IoU 达标优先的一对一匹配。验证按类别合并 TP、FP、FN 后宏平均。原轨迹、逐帧框、时间、分数和局部事件仅保存在 local/val 或 local/test 中。

## 冻结迁移与评价

- frozen.py 和 math_sampling.py 源自 ActivityAnalyzer b018f29 的 Sheep15 源码。D01 折种子 42，按编号预先指定，保留权重内的归一化参数和原任务、类别次序。S2 与 S7 采用 thresholds.csv 中 all、tol=0.03 的 R≤0.4 及 R≤0.4、I≤0.05、max G≤0.05。R 为总任务损失，I 为最多三步可减少的损失，G 是单步损失下降量。
- TES-V2 沿用源实验运动、局部残差和 CLIP 融合，采集频率约 6 Hz，运动约 5 Hz，整帧分析。每窗 3 次 CLIP 采样，提示词将羊替换为猪。末窗短于 5 秒时只用实际图像。TES 在实际窗口数上执行。A2 保留 120 窗、600 秒训练尺度，额外位置屏蔽。只读已选窗的实时或缓存轨迹。每次最多三个合法动作，B3 取原动作池首项，优先边界再看 TES 边际收益，B4 取最高预测价值。动态方法先用预算向下取半初始化，单窗时直接 TES。B0 仅完整观察一次。
- 每片四行为各有三个独立存在性查询，按 20 个窗口分组，计数、定位各覆盖整片。预算取整向下。感知表按原标注网格对齐，规划器只在窗内保持预测，第一条网格预测延伸至该窗左边界，末条截到该窗尾。仅合并相接或重叠场景区间。decision 记录为查询内相对窗口。计数精确相等、定位 F1@0.1 ≥ 0.90、存在性判断正确为严格成功。两边皆空定位记 1。存在性部分观察无阳性时拒答，严格正确率分母保留拒答。存在性 F1 按阳性检出，拒答阳性作漏检。错误早停指早停且未达标，lost 另计同轨迹用完预算能成功的情况。
- policies.csv 中观察次数为窗口工具调用数，ms 只含缓存回放。online.csv 在测试集首片 Walking 定位任务上单独按需解码，20% 上限，B0 全量。各策略复用驻留模型，单列冷启动和低成本扫描，包含特征的时间向需要特征的方法按完整成本计费。单次测量不能说明稳定加速。matched_quality.csv 仅比较离散实测点，列出达到 B4 同等或以上严格成功率的其他策略。

