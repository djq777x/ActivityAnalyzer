# CLAD Oracle V1 复现说明

本目录的正式策略不调用 LLM 和专业视觉识别器。场景级行为事件来自原 CLAD 多数票标注。只把实际选中区间内的裁剪片段交给策略，置信度缺省。P7 是有权试探候选分支的评价参考。模型、原始数据及缓存不入库。

## 环境与运行顺序

使用当前 Windows 主机，Python 3.10、PyTorch 2.5.1+cu121、CLIP ViT-B/32、PyAV 17.1.0，另需 numpy、pandas、scipy、opencv、Pillow、matplotlib、openai-clip。prepare.py 复用同仓库 clad_sampling/reproduce.py 下载与校验两份官方 ZIP 的代码，若整包传输中断可先执行 recover.py 分段取回视频。默认 C:/CLAD_Experiment。TEG_CLIP 指向原有权重，若不存在需先自行提供。本目录的实验配置为固定协议快照。请在独立副本运行，汇总脚本会更新其输出表。

```powershell
$py = 'D:\conda\envs\rtdetr\python.exe'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:TEG_CLIP = Join-Path $env:LOCALAPPDATA 'TEG-PlanNet\ViT-B-32.pt'
& $py -B -X utf8 prepare.py
& $py -B -X utf8 split.py
$env:VIDEO_ONLY = '0'
foreach ($group in '0','1') {
    $env:VIDEO_ONLY = $group
    foreach ($script in 'checks.py','learn.py','evaluate_clad.py','checks.py','summarize_oracle.py') {
        & $py -B -X utf8 $script
        if ($LASTEXITCODE -ne 0) { throw $script }
    }
}
```

## 导读

- split.py 读取 IDs_of_Involved_Subjects.txt。主划分按参与者隔离。bridge 包含跨集合双人片，不用于拟合、阈值选择或主测试均值。video_only 为不同的补充训练，种子 42 从 5000 组按视频的随机划分中按各行为事件量、阳性片数、时长、1 倍映射数和短片数量的平衡程度选择，未使用任何策略结果。
- oracle.py 定义理想感知、候选池与特征。所有目标查询范围是整片，不依赖先验阳性信息。状态包含任务与类别、时长和窗数对数、已看及剩余比例、事件密度、连续段、截断与空扩展计数、运动和语义分布。动作包含类型、先验、位置、与观察区的距离及可连接时长。固定 5 秒离散观察，尾段仅全扫可见。
- learn.py 复用 formal/src/teg_plannet.py 的 A2、Huber 及 AdamW。用 B5、均匀、随机三种起点，首、中、末状态取样，同一预算和起点过程按已看集合去重。深度不超过剩余预算或三步，逐节点重建菜单，I 允许零步，G 不截断。等长菜单分批，无伪动作。仅拟合数据估计标准化参数。内部验证最小损失存档。
- evaluate_clad.py 中 P0 随机，P1 均匀，P2 均匀加 CLIP，P3 B5，P4 固定邻域优先队列取当前仍合法的首项，否则选当前菜单首项，P5 V0，P6 A2，P7 菜单内单步真值最优，P8 全扫。P7 仅当前步最优，平局按原序。每轮通过原 Planner 产生 V0 建议和 TES 探索候选，优先保留两者，再取至多四个边界邻居并用其余次模收益候选补足真实可用数量。候选按窗口去重，重合时保留先出现的动作。P4–P7 共享初始 B5 和同一菜单生成函数，状态不同后候选可不同。
- 先冻结 fixed_queries，再基于验证轨迹选停止阈值，按原损失最小值加 0.02 范围内用窗最少优先；停止轨迹由固定策略相同前缀截断。wrong 为提前停止且超原任务容差或存在性拒答，worse 为相对固定预算损失上升。停止原因见 stopped_queries。采样未检出时存在性二元监督沿用 0，回答层保留证据不足。
- policy_comparison 中 scope=positive 仅汇总有该事件的查询，all 含阴性，空对空定位 F1=1。每个视频内先平均种子和类别，再等权跨视频。paired_differences 为 A2 减对照的任务损失，负值有利于 A2。accuracy 等对已回答样本计算，unconditional_positive_recall 将未答阳性算未命中。无分母留空。coverage 是回答覆盖率，fraction 是真实用时占比。action_summary 先按视频和种子算状态均值，未进入动态阶段者无动作指标。all_tied 包含单项，unique_hit 只算多候选唯一最优，partial_hit 只算部分并列，秩相关忽略常量。决策记录中的 gains 等由独立事后评分生成，不作为输入。
- checks.py 检查全部原片的标注裁剪、时间连续性及原 B5 历史选择，feature_recheck 比较当前与历史 B5 的同集合比例。one_x_sensitivity 仅一倍映射，仍沿用同一模型。trajectory.png 和 representative_trace.csv 固定为对应测试集中最长片的进食任务，40% 预算，A2 种子 42。
