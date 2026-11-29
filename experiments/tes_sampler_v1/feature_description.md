# 特征和标签

一行是同一录像的一个五秒窗在一个指定查询下的候选。主键为 video_id、query、window_id；start 为从原片起点算起的秒数。feature_table.csv.gz 保留 5,040 行、33 个连续特征，以及监督信息。录像编号、窗编号、时刻、类别标签与事件编号不进入数值特征。推理时只额外输入任务编码。

| 字段 | 定义 |
|---|---|
|cos_mean、max、min、top2、std、range（同用 cos_ 前缀）|窗内三个冻结图像向量与对应任务文本的余弦相似度统计，标准差用总体分母 3。cos_mean 与原 V0 分数校验一致。|
|global_norm、global_score、global_intensity|原流水线逐录像归一化的全局活动分、运动像素占比、补偿后平均绝对灰度差。|
|local_norm、local_topk、local_variance、fusion_score、global_minus_local|原归一化局部分、三格平均运动占比、格间方差、原等权融合及两个归一化分数的有符号差。固定沿用原录像内离线归一化，预测模型的标准化另按训练折拟合。|
|dist01、dist12、dist02|窗内三帧单位图像向量的 1−余弦；是全画面外观变化代理。|
|sem/global/local/visual × ctx_mean、ctx_max、center_minus_mean、trend|各用当前语义均值、全局归一化、局部归一化、三种视觉距离均值。在中心 ±2 个窗的最多 25 秒邻域计算均值、最大值、中心减均值和首尾差除以窗口步数。两端截断，不跨录像。这是离线查询。|

hard 为与同类事件有正时长交集的指示量，soft 为同类区间并集覆盖毫秒数 / 5000。event_overlaps 逐条保留 event_id:交集毫秒数；重叠事件的单独交集之和可能大于并集。eligible=False 表示与 uncertain 重叠且该类无确定正例；训练和窗口分类评价均屏蔽。不确定区间内明确标记的其他类正例可用。原七条均无人工不可判读区间；输入校验会拒绝其他情况。事件召回和预算仍按原有效时间轴评价。
