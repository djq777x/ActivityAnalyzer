# 旧实验清理记录

- 远程旧分支 `experiments/edinburgh-pig-transfer` 清理前为 `f2564eaef278bbb8e37acc5ee24c1a35c3b4d434`。相对 `september-pilot` 多 1 个提交，全部 50 个变更项均为 `experiments/edinburgh_pig_transfer/` 下新增文件。核查使用提交元数据和文件名，没有使用旧实验实现。
- 删除远程分支时以已核查的旧提交为条件。删除后远程比较接口返回 404。复核 `september-pilot` 指向 `b018f290371e1be620bd816291ecef8f608ccf5e`。
- 活动的两个原 ActivityAnalyzer 工作树和 Sheep15 副本中均未发现同名本地分支。按目录名、归档名和预测成员名搜索本地项目与下载区域，未找到可归属该旧实验的本地运行目录、缓存或文件。没有执行本地删除。
- 本机另有名为 Edinburgh_Pig_Audit 的早期数据审查目录，保留。原始彩色和深度视频、人工标注、原有羊只权重及结果均保留。
- 新实验基于原提交另建本地分支 `experiments/edinburgh-pig-transfer-v2`。
