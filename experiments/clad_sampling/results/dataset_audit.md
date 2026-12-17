# CLAD 快检

视频 62，目录 62，文件 440，标注 8846。仅探测流信息，特征阶段逐帧校验。

每文件一票，同类先取并集，严格过半的连续区间为事件。另算至少两票。两人均未标时不计帧 IoU。主任务至少 10 事件和 5 视频。

          size  nunique
task                   
drinking   133       51
eating     181       42
pouring     54       27
stirring    10        7

入选 ['drinking', 'eating', 'pouring', 'stirring']