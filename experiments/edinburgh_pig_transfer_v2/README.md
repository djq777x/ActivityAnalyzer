# Edinburgh Pig 与冻结 TEG-PlanNet 的数据审计

本目录的入口执行证据核验。正式回放要求原视频、独立人工标注和真实自动预测按源会话及片段号一一对应，并通过帧索引和采集时间轴核验。审计状态见 report.md。

## 复现

分别设置 `PIG_ANNOTATED` 为含日期目录与片段的标注根目录，`PIG_FFPROBE` 为 ffprobe 可执行文件，`SHEEP15_SOURCE` 为原工位实验目录。模型审计需原 PyTorch 环境及原检查点，其余入口使用 Python 3.10 标准库。

```cmd
python -B -X utf8 audit_inputs.py --annotated "%PIG_ANNOTATED%" --ffprobe "%PIG_FFPROBE%" --output .
python -B -X utf8 audit_source.py --source "%SHEEP15_SOURCE%" --output .
python -B -X utf8 download_official.py --output local/results_dataset.tar.gz
python -B -X utf8 fetch_official.py --annotated "%PIG_ANNOTATED%" --cache local --archive local/results_dataset.tar.gz
python -B -X utf8 reconcile_archive.py --index local/archive_index.csv --audit-dir .
```

已有官方归档时可跳过下载，直接给 fetch_official.py 的 `--archive` 传入现有文件。下载器校验每个字节范围，保留本地断点记录。扫描完成才会发布 archive_index.csv。归档和提取的二进制成员留在本地。人工记录数仅统计 JSON 已明确标为可见真值的条目。

- clip_audit.csv 保存压缩流的实际解码帧数、采集时间范围、原片哈希和标注来源键。
- archive_matches.csv 保存精确会话下同编号的预测成员数、同会话邻近编号及跨会话同编号位置。
- archive_sessions.csv 和 archive_summary.json 保存全归档扫描摘要。
- source_checkpoints.csv 和 source_versions.json 记录冻结权重、标准化尺寸、源域常数和验证阈值来源。源域检查点留在原实验目录。
