# Sheep15 Decision V3

基线 djq777x/ActivityAnalyzer 的 september-pilot 提交 b018f290371e1be620bd816291ecef8f608ccf5e。新分支 experiments/sheep-decision-v3。未使用 WorkBuddy 实验。按 00–08 编号进入各阶段查看 report.md 与指标。汇总阅读 FINAL_REPORT.md。

## 复现条件

需要持有授权的 15 段原片、原始 JSON、原感知项目、对应 Python 环境、ViT-B/32 和 Sheep15 本地特征、预测、权重、时间戳及训练状态。环境版本与哈希见 00_audit/runtime.json。GitHub 仅供代码和结果复核，无私有数据不能独立重算。请使用新工作目录和原快照只读副本。历史执行入口 vision 依赖 SHEEP_AGENT/config/teg.json，且会检查原 JSON 哈希。无完整缓存时先在独立基线副本按原项目说明生成。确认 15 份 .npy 和 .npz、1798 份预测、D01 等六折三种子 A2.pt 与 multi.pt 都在旧项目 local 目录。文件变更时请重建相应缓存。

在 PowerShell 中设置 SHEEP_SRC 指向有完整缓存的 sheep15_workstation_formal，SHEEP_DATA 指向 15 个 mp4 与项目 JSON 的目录，SHEEP_AGENT 指向原 SheepVideoAgent_VideoBrain_TEG。使用 Python 3.10 环境，在独立实验副本执行以下命令。

```powershell
$env:OMP_NUM_THREADS="1"
$env:MKL_THREADING_LAYER="SEQUENTIAL"
$env:PYTHONUTF8="1"
New-Item -ItemType Directory -Force private, figures
foreach ($script in 'core','reconstruct','attribution','sim','depth','roll','labels','train','ablate','local_llm','compare','checks_extra','supplement','verify_v3','final_checks','live','plots','finish') {
    python -B -u -X utf8 "src/$script.py"
    if ($LASTEXITCODE -ne 0) {throw $script}
}
```

历史运行的 D15 使用 ffprobe 解码帧时间而非损坏包。脚本检查校验值和帧数。不同 GPU、驱动及 FFmpeg 可能有数值和时间差。临时模型和在线断点写入 private，切换协议须换干净目录。local_llm.py 仅探测回环服务并提供单步适配器，本轮无可用本地模型。

## 口径与索引

- 原始协议在 configs/locked.json。T1、T2、T3、T4 在代码中的索引依次为 0、3、2、1，保持原有任务顺序。三个任务指示全零编码检索，不新增维度。阈值和编码保持开发验证性质。
- 训练和验证按机位隔离，原始感知训练数据独立性未经完全核实。每折重建规则只由对应验证机位决定，具体见 01_event_reconstruction/selected.json。原始损失和修复标签的状态采样分布不同，不可将两者比例差全部解释为 E5 的效果。
- B0 Full、B1 Uniform、B2 TES-V2、B3 random、B4 neighbor、B5 rule、B6 N0、B7 N5，另列 N6。B8 未执行，B9 oracle 只作诊断。固定控制组没有学习式停止头，作为用满预算的参照。按成本配对时固定方法按 N5 的实际窗数重选，动态方法在相同起点截到对应长度。视频级均值与机位等权差值不是同一估计量。
- 08_final_comparison/summary.csv 中 all_correct 是四任务含拒答成功率。forced3 是旧三任务强制评分。AE 为段数绝对误差，只在计数任务解释。定位用同类最大有效匹配数优先的一对一 tIoU，空空 F1 为 1。拒答不算成功。仅完整观察无阳性且无无效窗时输出否定，不能将此理解为已排除感知漏检。部分时段无分类用未知记录，未逐对象证明可靠阴性。对完整观察但局部无分类的否定仍应保守解释。unknown 和 pending 表给出缺口证据。false_alarm 和 true_negative 含拒答时不互补。
- 观测时间按五秒窗计，fine 调用一窗一次，具体帧数、检测和行为调用见 live.csv。静态、规则策略重复三次仅为同种子配对。种子均值和标准差见 seed_stats.csv，统计推断按机位成组，每组保留同源记录。所有缓存路径均限离线诊断。
- private 以及逐状态监督、精细轨迹、本地标注时间线、含真值的预测审计文件和原始日志不对外分发。不要直接将本地开发工作树的完整提交历史推送到远程。远端按允许文件单独建树。
