# CLAD V3

入口为本目录下的 run.cmd。使用 V1 的 Oracle、B5 和数据划分，V2 的训练与验证样本缓存、标准化张量和两组权重。需要 Python 环境包含 torch、numpy、pandas、scipy、scikit-learn 和 matplotlib 以及 V1 依赖。设置 CLAD_ROOT 指向包含 oracle_features.csv 的目录。权重和缓存未提交，单独克隆无法直接复跑。如缺失请先按 V1、V2 文档在独立副本复建两划分，保留 V1 stopped_queries.csv 及 V2 trajectories.csv 供一致性核验。

在 cmd 中使用 D:\conda\envs\rtdetr\python.exe 所在环境运行 run.cmd。建议在副本复跑，输出覆盖该副本的 V3 同名结果。模型权重、临时轨迹只写入 local。配置快照见 experiment_config.json，实际网格在 stop.py。不要在同一进程混用不同划分或调用多种训练模式。

根目录为参与者隔离，video_only 为补充划分。主表 stop_policy_comparison.csv 按 mode、weight、scope、tol、rule、task、budget、scopeQ 查询。normal 为正常输入，mask 为按原协议重训，shuffle 为循环错置。shared 和 task 为统一和分任务阈值。all/pos/neg 为全部、阳性、阴性。per_seed_results 和 per_video_results 记录主容忍度，n 包含重复运行，queries 已扣除种子重复。threshold_choices 的 False 表示无可行解。decision_trajectories 记录最大预算路径，task_trajectories 的 steps 为实际窗口。S7_audit 保留联合停止结果，v1_exact 为逐种子原始停止对照。配置、表头与图中符号解释见中文报告。
