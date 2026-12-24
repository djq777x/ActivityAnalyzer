from compare import *
def main():
 z=pd.read_csv(folder(8)/'live.csv')
 assert len(z)==8 and z[['path_equal','answer_equal','frames_equal']].all().all()
 p=P/'FINAL_REPORT.md'
 section='## 在线核验与未完成项'
 text=p.read_text().split(section)[0].strip()+'\n\n'+section+'\n\n'
 text+='预定 D01 首片行走和 D02 首片采食检索，10% 固定预算，四个策略各两次不同任务。本次实际解码并逐窗重跑 RT-DETR、ByteTrack 和 RA-TMFNet，完成后才读取细粒度缓存比对。8/8 的动作序列、帧数和最终证据片段一致。下表为两片算术平均，时间单位秒。\n\n|策略|检测帧数|行为调用|含初始化复用索引|分摊首次建库前的单任务成本|\n|---|---:|---:|---:|---:|\n'
 for m,d in z.groupby('mode'):
  text+=f'|{m}|{d.frames.mean():.1f}|{d.behavior_calls.mean():.1f}|{d.index_reuse.mean():.2f}|{d.first_build.mean():.2f}|\n'
 text+='\n索引构建在每片执行一次，首次成本按实测扫描和 CLIP 加载时间加回，非每项独立冷机重测。复用列包括模型初始化，不含预建 PTS。首个 TES 建库曾因 Windows 临时文件未关闭而在清理时中止，保留计算完毕的索引及其时间并关闭句柄后续跑。peak 为当次进程内 PyTorch 峰值，复用进程不包含另一次建库显存。N5 与规则复用耗时接近，未验证等预算下的系统提速。未测试自主停止的真实在线节时。\n\n局限包括单步大模型接口未实测、缺乏个体真值、检索初始定义失配、没有外部确认集。预测端只做场景归并。每个状态的候选动作收益在本地 all_gains，存储为差值，可由当前 R 反算后继损失。没有对所有动作另存逐一的边界和重复错误标签。历史和修复后的标签量级仅描述各自生成分布。\n'
 p.write_text(text,encoding='utf8')
 (P/'PROGRESS.md').write_text('\n'.join(x+(' 仅接口与阻塞记录，未执行大模型对照' if i==7 else ' 已运行，适用限制见 FINAL_REPORT.md') for i,x in enumerate(dirs)),encoding='utf8')
 keys=['init','query','index_reuse','first_build','peak','frames','detector_calls','behavior_calls','motion','clip','scan','seek_s','detector_s','behavior_s','tracker_s','planning_overhead']
 save(8,'live_mean',z.groupby('mode')[keys].mean().reset_index())
if __name__=='__main__':main()
