"""实验生命周期：流式统计、窗口日志、断点续跑、资源与真实结果报告。"""
import os,json,time,uuid,math,traceback,platform,sys,hashlib
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import cv2,numpy as np,pandas as pd,psutil
from .config import load_config
from .video_index import probe_video
from .video_reader import VideoReader
from .global_activity import preprocess,make_roi,compute_global
from .local_activity import compute_local
from .optical_flow import compute_flow
from .activity_map import finalize_windows
from .segment_selector import select_strategies
from .review_manager import review_candidates,save_reviews
from .visualization import render_plots
from .candidate_exporter import export_candidates

def write_json(path,data):
 path=Path(path); temp=path.with_suffix(path.suffix+'.tmp')
 temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
 os.replace(temp,path)
def write_csv(df,path):
 path=Path(path); temp=path.with_suffix('.tmp.csv'); df.to_csv(temp,index=False,encoding='utf-8-sig'); os.replace(temp,path)
def fingerprint(path):
 s=Path(path).stat(); return dict(size=s.st_size,mtime_ns=s.st_mtime_ns)
def read_journal(path):
 rows=[]
 if Path(path).exists():
  for line in Path(path).read_text(encoding='utf-8').splitlines():
   try: rows.append(json.loads(line))
   except json.JSONDecodeError: break
 return rows

def aggregate(index,samples,total,cfg):
 start=index*cfg['window_seconds']; end=min(total,start+cfg['window_seconds']); dur=end-start
 expected=max(1,int(math.ceil(dur*cfg['observation_fps']-1e-7))-(1 if index==0 else 0))
 row=dict(window_id=index,start=start,end=end,duration=dur,sample_count=len(samples),expected_samples=expected)
 row['coverage']=min(1,len(samples)/expected); row['valid']=bool(samples) and row['coverage']>=cfg['min_window_coverage'] and not any(x.get('gap',False) for x in samples)
 for k in ['global_score','global_ratio','global_intensity','global_raw_ratio','global_raw_intensity','brightness_offset','camera_shift_x','camera_shift_y','camera_shift_response','local_max','local_topk','local_variance','active_grid_ratio','flow_mean','flow_local_max','flow_topk','flow_significant_ratio']:
  vals=[x[k] for x in samples if k in x and np.isfinite(x[k])]; row[k]=float(np.mean(vals)) if vals else np.nan
 for key in ['grid_scores','grid_intensities','grid_valid_pixels','flow_grid_scores','flow_direction_histogram']:
  vals=[x[key] for x in samples if key in x]
  row[key]=json.dumps(np.nanmean(np.array(vals,dtype=float),axis=0).tolist()) if vals else '[]'
 regions=[x.get('significant_regions',[]) for x in samples]
 row['significant_regions']=json.dumps(max(regions,key=len) if regions else [])
 row['interference_fraction']=float(np.mean([bool(x.get('illumination_change') or x.get('shake_suspected')) for x in samples])) if samples else 0.
 flow=[x['flow_mean'] for x in samples if 'flow_mean' in x]; row['flow_temporal_std']=float(np.std(flow)) if flow else np.nan
 row['first_sample_time']=samples[0]['t'] if samples else np.nan; row['last_sample_time']=samples[-1]['t'] if samples else np.nan
 return row

def run_experiment(video=None,config=None,output_root='outputs',limit_seconds=None,resume_dir=None):
 if resume_dir:
  out=Path(resume_dir).resolve(); cfg=json.loads((out/'config.json').read_text(encoding='utf-8'))
  info=json.loads((out/'video_info.json').read_text(encoding='utf-8')); video=info['path']; total=info['analysis_duration']
  if fingerprint(video)!=info['fingerprint']: raise ValueError('原始视频已变化，不能续跑')
  if (out/'summary.json').exists() and (out/'experiment_report.md').exists(): raise ValueError('已完成的实验不会被覆盖，请新建实验')
 else:
  cfg=load_config(config)
  video=str(Path(video).resolve()); info=probe_video(video)
  if info['duration']<=0: raise ValueError('无法读取视频时长')
  total=min(info['duration'],limit_seconds) if limit_seconds else info['duration']
  if total<=0: raise ValueError('分析时长必须大于0')
  eid=datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
  out=Path(output_root).resolve()/eid; out.mkdir(parents=True,exist_ok=False)
  cfg['requested_observation_fps']=cfg['observation_fps']
  cfg['observation_fps']=min(cfg['observation_fps'],info['fps']) if info.get('fps',0)>0 else cfg['observation_fps']
  cfg['experiment_id']=out.name
  info.update(analysis_duration=total,fingerprint=fingerprint(video),roi_condition='full_frame' if not cfg.get('roi') else 'configured_polygon')
  write_json(out/'config.json',cfg); write_json(out/'video_info.json',info)
  project=Path(__file__).resolve().parents[1]
  sources=list((project/'src').glob('*.py'))+[project/'main.py']
  write_json(out/'source_manifest.json',{str(p.relative_to(project)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
 for d in ['logs','heatmaps','candidate_clips']: (out/d).mkdir(exist_ok=True)
 # 排他锁防止同一实验由两个进程并发写入。陈旧锁仅在PID已不存在时清除。
 lock=out/'run.lock'
 if lock.exists():
  old=json.loads(lock.read_text()); pid=old.get('pid')
  if pid and psutil.pid_exists(pid): raise RuntimeError('该实验仍在运行')
  lock.unlink()
 lock.write_text(json.dumps({'pid':os.getpid()}))
 write_json(out/'control.json',{'action':'resume'})
 journal=out/'windows.jsonl'; rows=read_journal(journal)
 if rows: journal.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')
 timing=defaultdict(float)
 checkpoint=out/'checkpoint.json'
 if checkpoint.exists(): timing.update(json.loads(checkpoint.read_text()).get('timing',{}))
 started=time.perf_counter(); prior_elapsed=timing.get('total_wall',0); paused_seconds=0
 proc=psutil.Process(); cpu_start=proc.cpu_times(); rss_peak=proc.memory_info().rss
 cv2.setNumThreads(int(cfg.get('cv_threads',2))); np.random.seed(cfg['seed'])
 next_index=len(rows); resume_at=min(total,next_index*cfg['window_seconds']); run_start=resume_at
 processed=resume_at; state='running'; all_errors=[]; reader=None
 reader_accounted=dict(decode=0.,decoded=0,sampled=0,errors=0)
 counts=dict(decoded_frames=0,sampled_frames=0)
 if checkpoint.exists(): counts.update(json.loads(checkpoint.read_text()).get('counts',{}))
 def sync_reader():
  if reader is None: return
  timing['decode']+=reader.decode_seconds-reader_accounted['decode']; reader_accounted['decode']=reader.decode_seconds
  for key,attr in [('decoded_frames','decoded'),('sampled_frames','sampled')]:
   value=getattr(reader,key); counts[key]+=value-reader_accounted[attr]; reader_accounted[attr]=value
  fresh=reader.errors[reader_accounted['errors']:]; reader_accounted['errors']=len(reader.errors)
  with (out/'logs'/'decode_events.jsonl').open('a',encoding='utf-8') as f:
   for e in fresh: f.write(json.dumps(e,ensure_ascii=False)+'\n')
 def progress(status):
  elapsed=prior_elapsed+time.perf_counter()-started
  active=time.perf_counter()-started-paused_seconds
  speed=(processed-run_start)/active if active>0 else 0
  data=dict(state=status,progress=min(1,processed/total),processed_seconds=processed,total_seconds=total,elapsed_seconds=elapsed,eta_seconds=(total-processed)/speed if speed>0 and status=='running' else None,pid=os.getpid(),output_dir=str(out),updated_at=datetime.now().isoformat())
  write_json(out/'progress.json',data)
  print(json.dumps(data,ensure_ascii=False),flush=True)
 def commit(index,samples):
  nonlocal processed,rss_peak
  sync_reader()
  row=aggregate(index,samples,total,cfg); rows.append(row)
  with journal.open('a',encoding='utf-8') as f: f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush(); os.fsync(f.fileno())
  processed=row['end']; rss_peak=max(rss_peak,proc.memory_info().rss)
  timing['total_wall']=prior_elapsed+time.perf_counter()-started
  write_json(checkpoint,dict(next_window=index+1,timing=dict(timing),counts=counts))
  progress('running')
 def control():
  nonlocal paused_seconds
  while True:
   try: action=json.loads((out/'control.json').read_text()).get('action')
   except (OSError,json.JSONDecodeError): action='resume'
   if action=='stop': return False
   if action!='pause': return True
   progress('paused'); t=time.perf_counter(); time.sleep(.5); paused_seconds+=time.perf_counter()-t
 try:
  progress('running'); previous=None; previous_t=None; mask=None; samples=[]; index=next_index
  if processed<total:
   reader=VideoReader(video,cfg,start=max(0,resume_at-1/cfg['observation_fps']),end=total)
   for t,frame in reader:
    if t<resume_at-1e-7:
     previous=preprocess(frame,cfg); previous_t=t; continue
    current_index=min(int(t/cfg['window_seconds']),int(math.ceil(total/cfg['window_seconds']))-1)
    while index<current_index:
     commit(index,samples); samples=[]; index+=1
     if not control(): state='stopped'; break
    if state=='stopped': break
    tic=time.perf_counter(); gray=preprocess(frame,cfg); timing['preprocess']+=time.perf_counter()-tic
    if mask is None: mask=make_roi(gray.shape,cfg)
    if previous is not None:
     feat={}
     if set(cfg['methods']) & {'global','local','fusion'}:
      tic=time.perf_counter(); feat,diff,motion=compute_global(previous,gray,mask,cfg); timing['global_difference']+=time.perf_counter()-tic
     if 'local' in cfg['methods'] or 'fusion' in cfg['methods']:
      tic=time.perf_counter(); feat.update(compute_local(diff,motion,mask,cfg)); timing['local_grid']+=time.perf_counter()-tic
     if 'flow' in cfg['methods']:
      tic=time.perf_counter(); feat.update(compute_flow(previous,gray,mask,cfg)); timing['optical_flow']+=time.perf_counter()-tic
     feat.update(t=t,gap=t-previous_t>cfg['max_sample_gap_factor']/cfg['observation_fps']); samples.append(feat)
    previous=gray; previous_t=t
   sync_reader()
   if state!='stopped':
    n=int(math.ceil(total/cfg['window_seconds']))
    while index<n: commit(index,samples); samples=[]; index+=1
  if reader and reader.sampled_frames and processed==total:
   if previous_t is not None and total-previous_t>max(1/cfg['observation_fps'],1/info['fps'])*1.6:
    all_errors.append(dict(type='unobserved_tail',start=previous_t,end=total))
  with (out/'logs'/'decode_events.jsonl').open('a',encoding='utf-8') as f:
   for err in all_errors: f.write(json.dumps(err,ensure_ascii=False)+'\n')
  write_csv(pd.DataFrame(rows),out/'activity_windows_partial.csv')
  if state=='stopped':
   timing['total_wall']=prior_elapsed+time.perf_counter()-started; write_json(checkpoint,dict(next_window=len(rows),timing=dict(timing),counts=counts)); progress('stopped'); return str(out)
  tic=time.perf_counter(); df=finalize_windows(pd.DataFrame(rows),cfg); timing['normalization_fusion']+=time.perf_counter()-tic
  write_csv(df,out/'activity_windows.csv'); write_json(out/'normalization_thresholds.json',df.attrs.get('thresholds',{}))
  tic=time.perf_counter(); candidates,comparison,overlaps=select_strategies(df,cfg)
  reviews=review_candidates(df,candidates,cfg,info); timing['candidate_selection']+=time.perf_counter()-tic
  write_csv(candidates,out/'candidate_windows.csv'); write_csv(comparison,out/'strategy_comparison.csv'); write_csv(overlaps,out/'strategy_overlaps.csv')
  write_csv(reviews,out/'review_candidates.csv'); progress('exporting')
  tic=time.perf_counter(); reviews=export_candidates(video,reviews,out,cfg); timing['clip_export']+=time.perf_counter()-tic
  write_csv(reviews,out/'review_candidates.csv'); save_reviews(out,reviews)
  if json.loads((out/'control.json').read_text()).get('action')=='stop':
   timing['total_wall']=prior_elapsed+time.perf_counter()-started; write_json(checkpoint,dict(next_window=len(rows),timing=dict(timing))); progress('stopped'); return str(out)
  if 'export_status' in reviews and (reviews['export_status']=='error').any(): raise RuntimeError('部分候选片段导出失败，详见review_candidates.csv，可修复后resume')
  tic=time.perf_counter(); render_plots(df,out); timing['visualization']+=time.perf_counter()-tic
  timing['total_wall']=prior_elapsed+time.perf_counter()-started; timing['paused_wall']=paused_seconds
  cpu=proc.cpu_times(); timing['process_cpu']+=cpu.user+cpu.system-cpu_start.user-cpu_start.system
  stats=pd.DataFrame([{'stage':k,'seconds':v} for k,v in timing.items()]); write_csv(stats,out/'runtime_statistics.csv')
  invalid=df.loc[~df['valid'].astype(bool),['start','end']].to_dict('records')
  summary=dict(frame_counts={**counts,'analyzed_frame_pairs':int(df.sample_count.sum()),'note':'decoded includes decoder seek/lookahead and repeated frames after resume; sampled includes warmup'},experiment_id=out.name,video=video,analysis_seconds=total,valid_seconds=float(df.loc[df.valid.astype(bool),'duration'].sum()),windows=len(df),invalid_intervals=invalid,decode_event_count=len((out/'logs'/'decode_events.jsonl').read_text(encoding='utf-8').splitlines()),global_low_local_high_window_count=int(df.global_low_local_high.sum()),state_counts=df['state'].value_counts().to_dict() if 'state' in df else {},review_counts=reviews['category'].value_counts().to_dict() if len(reviews) else {},runtime=dict(timing),peak_parent_rss_mb=rss_peak/2**20,cpu_count=psutil.cpu_count(),memory_gb=psutil.virtual_memory().total/2**30,python=sys.version,platform=platform.platform(),research_scope=cfg['research_scope'],source_previously_used_for_training=cfg.get('source_previously_used_for_training'),normalization_thresholds=df.attrs.get('thresholds',{}),roi_condition=info['roi_condition'],ground_truth_metrics_computed=False)
  if 'export_status' in reviews: summary['export_status_counts']=reviews.export_status.value_counts().to_dict()
  if 'actual_start' in reviews and 'actual_end' in reviews: summary['exported_clip_seconds_sum']=float((pd.to_numeric(reviews.actual_end,errors='coerce')-pd.to_numeric(reviews.actual_start,errors='coerce')).sum())
    # 仅依据本次数据报告，不将运动评分解释为行为标签。
  report=['# ActivityAnalyzer 探索性实验报告','',f'视频：{video}',f'分析范围：0–{total:.3f} 秒；有效时长 {summary["valid_seconds"]:.3f} 秒；窗口 {len(df)} 个。',f'实际帧统计：{summary["frame_counts"]}',f'ROI：{info["roi_condition"]}；采样 {cfg["observation_fps"]} FPS；分析分辨率上限 {cfg["width"]}×{cfg["height"]}。','', '## 研究定位','本实验仅验证工程原型并探索运动筛选现象，不构成论文独立测试集。数据是否已用于模型训练请见 summary.json；当前六月实测配置已明确记录该条件。九月多机位与稀有事件的结论需后续数据和人工审核支持。','运动活跃度不等于行为类别；本报告未计算准确率、事件召回率、Precision、Recall 或 F1。','', '## 实测耗时（秒）', stats.to_csv(index=False), '## 预算与候选分布',comparison.to_csv(index=False),'## 审核候选数量',json.dumps(summary['review_counts'],ensure_ascii=False),'', 'B 类用于寻找全局相对较低且局部相对较高的窗口，数量为零也是有效结果；没有人为放宽阈值或重复填充。E 类为采样策略分歧。RANDOM 取自完整时间轴，包含不可判定窗口。','', '## 数据质量与局限',f'解码/时间戳事件 {len(all_errors)} 条；无效区间 {json.dumps(invalid)}。','采用每个评分自身的分位数和归一化，保留原始特征。所有阈值、方法和预算见 config.json；实际分位阈值见 normalization_thresholds.json。','片段前后上下文仅用于审核，其导出总时长单独统计，不计入候选采样预算。不同类别可引用同一窗口。','父进程峰值内存为按窗口采样估计，不包括 FFmpeg 子进程。方法耗时包含共享预处理之外的相应计算，B5 为可解释加权基线。','', '## 后续审核及正式实验依据','优先审核 B 类及 E 类，确认是否为少数个体运动，排除水印、围栏外活动、光照和抖动。结合随机窗口审核估计候选偏差，再设计正式标注方案；当前结果不能证明候选即真实羊只事件。','保存各方法的候选时长交并比、预算、空间分布及耗时，用作 TAAS-Net 特征和采样策略的比较起点。']
  (out/'experiment_report.md').write_text('\n'.join(report),encoding='utf-8'); write_json(out/'summary.json',summary); progress('complete'); return str(out)
 except BaseException:
  (out/'logs'/'error.txt').write_text(traceback.format_exc(),encoding='utf-8'); progress('failed'); raise
 finally:
  lock.unlink(missing_ok=True)
