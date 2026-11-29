"""按容器 PTS 流式解码；只保留当前帧，采样时刻使用整数索引而非累加。"""
import math,time
import av
class VideoReader:
 def __init__(self,path,config,start=0,end=None):
  self.path=str(path); self.config=config; self.start=start; self.end=end
  self.decode_seconds=0.; self.errors=[]; self.decoded_frames=0; self.sampled_frames=0
 def __iter__(self):
  cfg=self.config; hz=cfg['observation_fps']; target=math.ceil(self.start*hz-1e-8)
  last=None; previous_decode=None
  with av.open(self.path) as container:
   stream=container.streams.video[0]; stream.codec_context.thread_count=cfg.get('decode_threads',4)
   origin=float((stream.start_time or 0)*stream.time_base)
   if self.start>0:
    # 无索引监控流的seek可向后落点，预留60秒只解码不采样的预滚。
    preroll=max(0.,self.start-float(cfg.get('seek_preroll_seconds',60)))
    if preroll>0: container.seek(int((preroll+origin)/float(stream.time_base)),stream=stream,backward=True)
   for packet in container.demux(stream):
    tic=time.perf_counter()
    try: frames=packet.decode()
    except av.FFmpegError as exc:
     self.errors.append(dict(type='decode_error',time=previous_decode,message=str(exc)))
     self.decode_seconds+=time.perf_counter()-tic; continue
    self.decode_seconds+=time.perf_counter()-tic
    for frame in frames:
     self.decoded_frames+=1
     if frame.pts is None:
      self.errors.append(dict(type='missing_pts',time=previous_decode)); continue
     t=float(frame.pts*frame.time_base)-origin
     if previous_decode is not None and t<=previous_decode:
      self.errors.append(dict(type='non_monotonic_pts',time=t)); continue
     previous_decode=t
     if self.end is not None and t>=self.end-1e-7: return
     if t+1e-7<target/hz: continue
     if last is not None and t-last>cfg.get('max_sample_gap_factor',1.6)/hz:
      self.errors.append(dict(type='sample_gap',start=last,end=t))
     tic=time.perf_counter()
     scale=min(cfg['width']/frame.width,cfg['height']/frame.height,1.)
     w=max(1,int(round(frame.width*scale))); h=max(1,int(round(frame.height*scale)))
     array=frame.reformat(width=w,height=h,format='bgr24').to_ndarray()
     self.decode_seconds+=time.perf_counter()-tic
     self.sampled_frames+=1; last=t
     yield t,array
     target=max(target+1,math.floor((t+1e-7)*hz)+1)
