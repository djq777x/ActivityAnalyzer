# TEG-PlanNet formal

在已有本地 ActivityAnalyzer-september-pilot 根目录用 PowerShell 运行。先配置原片与场景标注所在目录，可以分开。盘符由实际数据位置决定，脚本会递归匹配冻结文件名。

```powershell
$env:TEG_VIDEO_ROOT = 'D:\djq\9月'
$env:TEG_ANNOTATIONS = 'D:\djq\9月'
& 'D:\conda\envs\rtdetr\python.exe' -B experiments/teg_plannet_formal/src/run_pipeline.py
```

同一命令断点续跑。可通过 TEG_MODEL_ROOT、TEG_FFMPEG、TEG_CLIP、TEG_CLIP_SITE、TEG_CACHE 指定模型工程、解码器、CLIP 权重、CLIP 隔离依赖目录和私有缓存根。工位已有默认值。项目所在盘空间有限，新增视频宜放在有充足空间的外部存储上。设置 TEG_CACHE 前请完整复制原 local 文件夹，避免重复生成。训练产物放在缓存根 weights 内。原片、个体预测、场景真值、状态监督及模型权重不对外发布。源环境为 Python 3.10、PyTorch 2.5.1+cu121，需原 rtdetr 依赖与已冻结的历史代码、配置及本地缓存。

- [数据清单](reports/dataset_report.md)
- [复现审计](reports/implementation_audit.md)
- [阶段报告](reports/formal_experiment_report.md)

只运行 D01 工程测试可执行同一 Python 下的 experiments/teg_plannet_formal/src/test_development.py。未提供数据时正式训练保持暂停。

## 前 600 秒导出与开发验证

若传入带原视频名的前 600 秒 MP4，需同步 video_mapping.csv（与已核验的 6 条导出同格式），保留转移清单和原始帧相对 PTS。按文件名合并多批清单，不要丢失前批映射。默认 25 fps 指名义帧率，导出按 PTS 归窗。运行 src/run_pipeline.py 后，在同一根目录可运行 python -B experiments/teg_plannet_formal/src/development_cv.py 做单独的六视频开发组验证。请保留原工作区的全部私有缓存及上游依赖。

- [转移校验](reports/transfer_audit.md)
- [开发组交叉验证报告](reports/development_cv.md)
