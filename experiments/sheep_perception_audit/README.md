# Sheep15 感知专项核查

先读 [中文报告](FINAL_PERCEPTION_AUDIT_REPORT.md) 和 [模型核对](model_config_audit.md)。基线为 experiments/sheep-v4a-real 的 1934a7af07df74a058b732efeaeae9e7aefe1ab3。本目录不训练，不运行采样与决策。

## 本机使用

打开桌面“羊只行为识别异常检查”或 private/index.html，点击“优先 10 段”。主视频中白框为焦点目标，右侧提供有效片段起止秒。D16 的 15 秒主画面配有 5 秒本窗局部特写。No track 表示当前帧未找到该 ID。场景标签不会附给单只羊。灰色无行为输出不等价于阴性。Excel 为 outputs/Sheep15/manual_review.xlsx，筛选编号后在 M 至 O 列填写。开始及结束列是主视频在原片中的秒数，行为取所选片段中点或无输出窗中点，分数是所选片段分数。无分类且有轨迹时列出本窗 ID。

private/data_alignment_audit.csv 保存片名、原始标注文件及 ROI。private/scene_units.csv 是 1 秒和 5 秒多标签明细，valid_ids 为活动分类 ID 数，ids、local_ids 为触发本类的 ID 数和编号，duration 是本单元实际支持秒数，run 是最长同轨支持段，c 是最高分类分数。private/intervals.csv 含原始及对齐起点。private/boxes 为补跑帧级证据。所有这些文件、页面、复核表、视频和截图仅限工位本机。summary 按文件名排序映射到 V01–V15，图表不含监控画面。

## 复现

在包含同级 V3、V4A 和 V4A Real 文件的独立工作树中操作。需预先具备经授权的本地数据、原模型工程和冻结缓存。公开文件无法独自重建这些私有输入。必须使用匹配的原版模型环境，具体版本见 TESTS.md。

进入本目录，将环境变量 SHEEP_SRC 指向带 online.py 与 local 子目录的工位正式实验目录，SHEEP_DATA 指向 15 段裁剪视频及工程 JSON 所在目录，SHEEP_AGENT 指向带 config/teg.json 与 live_tool.py 的原智能体，SHEEP_V4A 指向含 private、frozen.json 的原 V4A 实验根目录。需能读取配置指向的 ffmpeg、同目录 ffprobe、原 RT-DETR 工程及行为推理入口。使用新输出目录所在的工作树，避免重写自己的复核内容。

```bat
set OMP_NUM_THREADS=1
set MKL_THREADING_LAYER=SEQUENTIAL
set PYTHONUTF8=1
python -B alignment.py
python -B pick.py
python -B capture.py
python -B render.py
python -B extra.py
python -B standing.py
python -B tracking.py
python -B metrics.py
python -B track_check.py
python -B confirm.py
python -B spatial.py
python -B evidence.py
python -B figures.py
python -B review.py
node workbook.mjs
python -B verify.py
node --check private/review_check.js
node page_test.mjs
python -B shortcut.py
```

- 采样固定 seed 42，D01、D03、D02 分散取窗。D16 先保证两个视频各 5 段每种类型，再尽量错开，含高分、接近 0.65 和随机焦点。高分冲突要求至少 0.90。对照 8 段在焦点时刻四类集合相同，另 2 段只保证选定类别相符。样本用于找问题，不能据此估计总体比例。
- capture 补取主视频所需窗口，另做 5 个无输入窗口的全画面推理。extra 补其余 D16 卧躺窗，standing 补其他 D16 窗，tracking 补 D01 有输入无分类的剩余窗口。补取范围互斥，支持断点续跑。新运行应使用干净的 private 目录。render 可在主任务完成后运行，若并行则需要先生成 D01 的全图对照 JSON。GPU 脚本失败时先查日志，不要单独等待 render。
- E5 支持区间复算调用原 V4A 的 policy.view；无动作选择。config.json 记录冻结协议，关键匹配条件也通过代码断言固定。confidence 与 duration 对照互相独立。脚本不改任何原工程。
- Node 环境需提供 @oai/artifact-tool 和 playwright，浏览器检查使用本机 Edge。复核表已存在时 workbook.mjs 停止，防止损坏人工填写内容。shortcut.py 仅创建本地 URL 快捷方式。
- CSV 中 all 为全部有效单元，answered 只计有输出单元。micro 行按四个标签相加，total、unknown、unknown_positive 等是标签单元数；单个类别行才是秒数或窗口数。F1 分母为零时留空，defined 记录参与宏平均的类数。预测与标注占比绝对误差均以当前统计范围为分母。
