# 复现与调用
将本目录放在 september-pilot 仓库 experiments/tes_sampler_ablation 下，基线提交见 config.json。复用兄弟目录 tes_sampler_v2_math 的证据、权重和历史选窗，以及仓库 src/tes_sampler/math_sampling.py。支持此前本地打包布局。Python 3.11，NumPy、pandas、Matplotlib，使用已有实验环境。进入本目录运行：

~~~powershell
python -B test_constant.py
python -B run.py
python -B evaluate.py --annotations "<正式标注目录>"
python -B run.py --video D01_20260913072532 --query running --budget 0.2 --method A6
~~~

最后一条按视频 ID、查询和预算输出按选择顺序排列的 CSV，包含时间、证据分数、选择阶段及 facility 边际收益。预算按候选数量四舍五入、至少一窗。原视频路径和未缓存视频的提取接口待接入。当前数据使用连续五秒窗口。均匀网格相位 0.5，排序同分优先早窗，纯时间常数权重单独执行贪心；其余沿用现有平坦回退。B/C 使用已归一化的冻结证据，常量列按原 fuse 处理。四档结果为开发集采样评价。真实行为分析需另行验证。只读原始标注和历史结果；重新运行将更新本目录新实验的同名输出。原始实验清单与哈希见 runtime.json、verification.json。
