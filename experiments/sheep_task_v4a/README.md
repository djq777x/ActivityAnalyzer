# Sheep15 V4A 多任务观察策略验证

先看 [完整报告](FINAL_REPORT.md)、[固定预算](summary/comparison.csv)、[同题差](summary/paired.csv) 和 [按题选择的留出结果](summary/choice_paired.csv)。

## 复现

使用实验分支 experiments/sheep-task-v4a 的新工作树。父版本为 experiments/sheep-decision-v3 的 f59520be67ea01f34bcddfaddf28f71ad2995985。工位本地 62af00a 比公开树多 12 个私有或中间文件，差异清单保存在本地 private/diff.txt。独立工作树以临时索引复原公开树 ef208cb3828d3a8548b67b308b7696fda95b2abe，文件树核对相同。本地基准快照 a966b9c 与远端提交历史不同，远端直接以 f59520b 为父，严禁推送本地私有历史。

1. 使用 V3 的 Python 3.10 环境，依赖清单见 [运行环境](../sheep_decision_v3/00_audit/runtime.json)。设置 SHEEP_SRC 指向具有完整 local 缓存、历史结果、协议及同级依赖的 sheep15_workstation_formal，SHEEP_DATA 指向获授权的原片与标注目录，SHEEP_AGENT 指向原智能体工程。SHEEP_HISTORY 可指向七片历史 CSV 目录。仅使用可信本地缓存。
2. 在新工作树本目录执行 `python -B -X utf8 run_all.py`。需要原片、FFmpeg、历史 SHA 清单、模型及其配置完成只读校验，无授权数据只能核查汇总。不要在原结果目录重跑。历史模块在导入时依赖原配置及相邻路径。锁定文件与 [核心源码指纹](protocol_hashes.json) 对应，私有文件指纹在本地 frozen.json。
3. 顺序为 prepare → reference → tests → 20、10、40 各自的 policy、actions、score → summarize → plots → review → verify。本轮分阶段实际执行，progress.txt 记录批量子进程。脚本不会训练或在线推理。测试仅用构造输入核查逻辑，所有正式感知来自旧缓存。review 在评分后独立生成三帧抽检图，不更改指标。
4. 本地 private 包含 inventory.csv、queries.jsonl、gold.jsonl、facts.json、full.pkl、按预算的 paths、trajectory、questions、fixed、stop、first、initial、gains、pools、cross、depth、preferences、cases、failures、review。CSV 压缩文件可直接用 pandas.read_csv 读取。Q 加序号标识原片行为组，A–D 后缀标识题型。轨迹用 uid、seed、m、b 与 n 联合定位，i 为零基窗号，时间区间为 [5i,5i+5)，p 为条件选择概率，ret 为起止秒及原子置信度。每条相同选窗路径对应四个答案。全扫描原子及合并时间线在 full.pkl，无分类掩码与运行计数在 observed.pkl。单片图在 figures/timeline.png。上述私有明细不发布。
5. summary 的 comparison、by_camera、by_class、trend_class 分组汇总。C 与 bias 是百分点，Closs 为拒答损失计 1 的比例误差。D 是最高集合完全正确或正确识别无峰，peak 为明显峰题有交集，offset 为双方均有峰的最近距离秒数，false_peak 只在无峰题计算。A 的 F1 把正例拒答计入未检出，answered_F1 仅按已回答统计，false_no 只计明确错误否定。cap 为首次成功窗号或未成功预算上限，ever 是曾成功。index_s 为按用到 TES 计入的历史建库时间，不包括 PTS 建库。*_trials 含重复种子，*_cams 为有有效分母的机位数。
6. paired 及 camera_diff 计算 x 减 y，C 越低越好。choice 前缀表示验证选策略。start、with_initial、common 分别为起点、起点和终点都可答、七策略终点都可答。独立起点策略只参照共同样本。stop_all 含未校准折的固定结果，stop_calibrated 只含校准成功折。under_early 是早停子集可避免失败率。C 用 delta_pp 和 worse_early。pools、cross、depth 为起点反事实诊断，loss_first 表示用后者最佳动作时前者的平均遗憾，loss_second 反之。qa 表按未重复基本组统计。verified 为实际轨迹及 V3 候选池检查。
