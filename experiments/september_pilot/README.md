# 九月羊场监控采样实验

14 条录像，各分析前 600 秒。实测 1,680 个窗口，其中 1,678 个有效。全程使用 Global、Local 和二者等权融合。B0 为完整有效范围，B1 为均匀采样，B2、B3、B5 分别按 Global、Local、Fusion 排序。人工事件标注仍待完成。

[完整报告](experiment_summary.md) · [TES-Sampler 模块核查](TES-Sampler模块实现情况报告.md) · [运行配置](experiment_config.json) · [结果与审核表](results/)

![各录像计算耗时与各预算下方法间时间交并比](figures/pilot_summary.png)

## 查阅结果

results/september_pilot_selection.csv 记录样本、文件名时间、选取原因和分析范围。所有公开表中的 full_path 和 JSON 中的 video 均以源文件名代替本地绝对路径，表间可用 video_id 和 window_id 关联。视频起点为 0 秒。experiment_log.json 保留逐条帧数、窗口、模块计时、内存和归一化阈值；decode_events.json 保存原始采样时间戳异常。D15 的一次时间戳间隙影响两个相邻窗口，预算以 590 个有效秒计算。方法间 IoU 表示采样时段的交并比。

先按 full_range_annotation_review.csv 审核整个时间范围，在 event_annotation_template.csv 登记真实事件，再用 candidate_window_review.csv 对照采样策略。空白事件行表示待审核。

## 复现方法

原分析器版本为 ab9d0b569ae1c2cbf111ae307181837d5ae4da26。请从本分支仓库根目录运行以下 PowerShell 命令。复现视频结果需要自行提供与选择清单对应的 14 个原始文件，脚本在指定目录递归匹配文件名。输出请指定一个尚不存在的目录。下列路径为示例。

~~~powershell
python -m venv .venv-september
$python = '.\.venv-september\Scripts\python.exe'
$pilot = 'experiments/september_pilot'
& $python -m pip install --no-cache-dir -r "$pilot/requirements.txt"
& $python "$pilot/scripts/replay.py" --video-root '<录像根目录>' --output '<新的结果目录>'
~~~

使用 Python 3.11.7。每条录像产出一个独立目录，其中 activity_windows.csv 保存窗口评分，candidate_windows.csv 保存逐策略选中窗口，strategy_comparison.csv 和 strategy_overlaps.csv 保存预算与重合统计，summary.json 保存运行记录。复现实测耗时会随硬件和系统负载变化。仅重画上图可运行以下命令，无需访问录像。

~~~powershell
& $python "$pilot/scripts/plot_results.py"
~~~

scripts/original/ 保存实际使用的选样、分批分析、续跑、汇总和验收脚本，供核对选择顺序和表格生成逻辑。它们依赖当时的工作目录、桌面元数据表及本地绝对路径，部分脚本会写入 outputs，直接复现请使用 replay.py 并使用新的输出目录。首次调度器在有效时长低于 595 秒时退出，复核后对剩余三条继续执行；已发布结果保留有效掩码。原始录像、任务模型和人工真值未随包分发。
