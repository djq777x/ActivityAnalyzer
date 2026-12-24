# Edinburgh Pig BehaviorLens 感知验收

[报告](perception_validation_report.md)及[数据审计](dataset_audit.md)记录阶段一结果。experiment_config.yaml 与 model_provenance.json 记录模型来源和运行设置。

原数据、权重和缓存留在本地。使用原 PyTorch 环境，设置 PIG_ANNOTATED 指向标注视频目录，PIG_WEIGHTS 指向已下载的 best.pt。隔离加载采用 safe_checkpoint.py 的权重限制，并在低权限、网络受限的进程中运行。设置独立 YOLO_CONFIG_DIR、YOLO_OFFLINE=true、MKL_THREADING_LAYER=SEQUENTIAL。

```cmd
python -B -u perception.py --weights "%PIG_WEIGHTS%" --annotated "%PIG_ANNOTATED%" --inventory video_manifest.csv --output local/predictions
python -B evaluate_perception.py --annotated "%PIG_ANNOTATED%" --predictions local/predictions --output .
python -B visualize_perception.py --annotated "%PIG_ANNOTATED%" --predictions local/predictions --output .
```

局部逐帧预测和事件保存在 local/predictions 的逐视频子目录。定点失败示例放在 qualitative_examples，含原视频帧，仅在本地使用。检测低阈值候选只用于 AP。
