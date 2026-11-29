"""按实际时间戳导出审核片段和窗口平均局部热力图。

不修改原始文件。默认以原分辨率、CRF 0 重新编码视频以精确裁剪。
实际起止时间来源于源视频首帧 PTS 与输出容器时长，不冒充采样预算。
"""
from pathlib import Path
import json
import hashlib
import re
import os
import shutil
import math
import subprocess
import time
import av
import cv2
import numpy as np
import imageio_ffmpeg


def _frame_at(video, seconds):
    """从已确认的前置关键帧解码，避免MPEG-PS快速seek落在请求时间之后。"""
    requested=max(0.,float(seconds)); key_time=_preceding_keyframe(video,requested)
    with av.open(str(video)) as container:
        stream=container.streams.video[0]; origin=float((stream.start_time or 0)*stream.time_base)
        if key_time>60: container.seek(int((origin+key_time-60)/float(stream.time_base)),stream=stream,backward=True)
        active=False
        for packet in container.demux(stream):
            if not active:
                if packet.pts is not None and packet.is_keyframe and abs(float(packet.pts*stream.time_base)-origin-key_time)<.1: active=True
                else: continue
            for frame in packet.decode():
                if frame.pts is not None:
                    t=float(frame.pts*frame.time_base)-origin
                    if t+1e-7>=requested: return frame.to_ndarray(format='bgr24'),t
    raise ValueError('指定时间未解码到视频帧')


def _heatmap(video, row, destination, cfg):
    requested=(float(row['start'])+float(row['end']))/2
    frame, actual = _frame_at(video,requested)
    if actual>=float(row['end']): raise ValueError('代表帧不在统计窗口内')
    scale = min(1., float(cfg.get('heatmap_max_width', 1280)) / frame.shape[1])
    if scale < 1:
        frame = cv2.resize(frame, (int(frame.shape[1]*scale), int(frame.shape[0]*scale)), interpolation=cv2.INTER_AREA)
    scores = row.get('grid_scores', '[]')
    if isinstance(scores, str):
        scores = json.loads(scores)
    array = np.asarray(scores, dtype=float)
    nr, nc = int(cfg.get('grid_rows', 8)), int(cfg.get('grid_cols', 8))
    if array.size != nr * nc:
        raise ValueError('热力图网格数与配置不匹配')
    array = np.nan_to_num(array.reshape(nr, nc), nan=0.)
    maximum = float(np.max(array))
    heat = np.uint8(np.clip(array / maximum if maximum > 0 else array, 0, 1) * 255)
    heat = cv2.resize(heat, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
    colored = cv2.applyColorMap(heat, cv2.COLORMAP_TURBO)
    overlay = cv2.addWeighted(frame, .70, colored, .30, 0)
    for x in np.linspace(0, frame.shape[1]-1, nc+1).astype(int):
        cv2.line(overlay, (x, 0), (x, frame.shape[0]-1), (130, 130, 130), 1)
    for y in np.linspace(0, frame.shape[0]-1, nr+1).astype(int):
        cv2.line(overlay, (0, y), (frame.shape[1]-1, y), (130, 130, 130), 1)
    cv2.putText(overlay, 'Window-mean activity; per-window color scale max=%.4f' % maximum,
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, .85, (255,255,255), 2)
    ok, encoded = cv2.imencode('.png', overlay)
    if not ok:
        raise ValueError('PNG 编码失败')
    destination.write_bytes(encoded.tobytes())
    destination.with_suffix('.json').write_text(json.dumps(dict(requested_frame_time=requested,actual_frame_time=actual,window_start=float(row['start']),window_end=float(row['end']),color_scale_max=maximum),indent=2),encoding='utf-8')


def _preceding_keyframe(video, requested):
    # MPEG-PS 文件即使扩展名为mp4，seek也可能落在目标后；提前扫描关键帧。
    with av.open(str(video)) as container:
        stream=container.streams.video[0]; origin=float((stream.start_time or 0)*stream.time_base)
        if requested>60: container.seek(int((origin+requested-60)/float(stream.time_base)),stream=stream,backward=True)
        previous=None
        for packet in container.demux(stream):
            if packet.is_keyframe and packet.pts is not None:
                t=float(packet.pts*stream.time_base)-origin
                if t>requested+1e-6: break
                previous=max(0.,t)
        if previous is None:
            if requested<.001: return 0.
            raise ValueError('找不到请求时刻之前的可解码关键帧')
        return previous


def _payload_hash(packet, codec):
    data=bytes(packet)
    if codec not in ('hevc','h264'): return hashlib.sha256(data).hexdigest()
    if data.startswith(b'\x00\x00\x00\x01') or data.startswith(b'\x00\x00\x01'):
        nals=[x.rstrip(b'\x00') for x in re.split(b'\x00\x00\x00?\x01',data) if x]
    else:
        nals=[]; i=0
        while i+4<=len(data):
            n=int.from_bytes(data[i:i+4],'big');i+=4
            if n<=0 or i+n>len(data): raise ValueError('无法解析MP4 NAL长度')
            nals.append(data[i:i+n].rstrip(b'\x00'));i+=n
    slices=[x for x in nals if x and (((x[0]>>1)&63)<=31 if codec=='hevc' else 1<=x[0]&31<=5)]
    if not slices: raise ValueError('关键帧没有VCL载荷')
    return hashlib.sha256(b''.join(slices)).hexdigest()


def _copied_timestamps(source, output, requested_start, requested_end):
    # 源码复制时用首个关键帧压缩载荷哈希匹配原视频，防止 seek 或 B 帧时移导致错误时间。
    first_key_hash = None
    output_anchor = None
    minimum, maximum = float('inf'), -float('inf')
    with av.open(str(output)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or 25)
        for packet in container.demux(stream):
            if packet.pts is None:
                continue
            pts = float(packet.pts * stream.time_base)
            duration = float(packet.duration * stream.time_base) if packet.duration else 1/fps
            minimum, maximum = min(minimum,pts), max(maximum,pts+duration)
            if packet.is_keyframe and first_key_hash is None:
                first_key_hash = _payload_hash(packet, stream.codec_context.name)
                output_anchor = pts
    if first_key_hash is None:
        raise ValueError('导出的码流中无关键帧')
    source_anchor = None
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        origin = float((stream.start_time or 0) * stream.time_base)
        target = max(0., requested_start-30) + origin
        container.seek(int(target/float(stream.time_base)), stream=stream, backward=True, any_frame=False)
        for packet in container.demux(stream):
            if packet.pts is None:
                continue
            pts = float(packet.pts * stream.time_base)-origin
            if packet.is_keyframe and abs(pts-requested_start)<.1 and _payload_hash(packet, stream.codec_context.name) == first_key_hash:
                source_anchor = pts
                break
            if pts > requested_end+5:
                break
    if source_anchor is None:
        raise ValueError('无法用原码流关键帧校验片段时间；未报告猜测时间')
    return source_anchor + minimum-output_anchor, source_anchor + maximum-output_anchor


def _copy_stream(video, destination, start, end):
    # 精确选择源压缩包再封装，避免无索引MPEG-PS的FFmpeg快速seek跳过期望起点。
    with av.open(str(video)) as source, av.open(str(destination),'w',format='mp4') as target:
        stream=source.streams.video[0]; origin=float((stream.start_time or 0)*stream.time_base)
        output=target.add_stream_from_template(stream); active=False; shift=None
        if start>60: source.seek(int((origin+start-60)/float(stream.time_base)),stream=stream,backward=True)
        for packet in source.demux(stream):
            if packet.pts is None or packet.dts is None: continue
            t=float(packet.pts*stream.time_base)-origin
            if not active:
                if packet.is_keyframe and abs(t-start)<.1: active=True; shift=packet.dts
                else: continue
            if float(packet.dts*stream.time_base)-origin>=end: break
            packet.pts-=shift; packet.dts-=shift; packet.stream=output; target.mux(packet)
        if not active: raise ValueError('未找到准确起始关键帧，未导出猜测时间')


def _run_ffmpeg(command, cfg):
    run = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace',
                         timeout=cfg.get('export_timeout', 240), creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if run.returncode:
        raise RuntimeError(run.stderr[-2000:])


def export_candidates(video, reviews_df, outdir, cfg):
    """原码流保质导出，实际PTS由关键帧压缩载荷匹配验证；安全控制逐片段生效。"""
    out=Path(outdir); clips=out/'candidate_clips'; maps=out/'heatmaps'
    for p in [clips,maps,out/'logs']: p.mkdir(parents=True,exist_ok=True)
    result=reviews_df.copy(); cache={}; ffmpeg=cfg.get('ffmpeg_path') or imageio_ffmpeg.get_ffmpeg_exe()
    enable=bool(cfg.get('export_clips',True)); crf=cfg.get('export_crf',cfg.get('clip_crf',0)); preset=cfg.get('export_preset',cfg.get('clip_preset','ultrafast'))
    for field in ['clip_path','heatmap_path','actual_start','actual_end','export_status','export_error','preview_path']:
        if field not in result: result[field]=''
    result['export_status']='pending' if enable else 'disabled'
    export_started=time.perf_counter(); done=0
    def save():
        temp=out/'review_candidates.tmp.csv'; result.to_csv(temp,index=False,encoding='utf-8-sig'); os.replace(temp,out/'review_candidates.csv')
    def control():
        while True:
            try: action=json.loads((out/'control.json').read_text()).get('action','resume')
            except (OSError,ValueError): action='resume'
            if action=='stop': return False
            if action!='pause': return True
            update_progress('paused'); time.sleep(.5)
    def update_progress(state='exporting'):
        try: p=json.loads((out/'progress.json').read_text())
        except (OSError,ValueError): p={}
        elapsed=time.perf_counter()-export_started
        p.update(state=state,export_completed=done,export_total=len(result),export_elapsed_seconds=elapsed,eta_seconds=(len(result)-done)*elapsed/done if done else None)
        temp=out/'progress.tmp.json'; temp.write_text(json.dumps(p,ensure_ascii=False),encoding='utf-8'); os.replace(temp,out/'progress.json')
        if state=='exporting': print(json.dumps({'state':state,'export_completed':done,'export_total':len(result),'export_elapsed_seconds':elapsed,'eta_seconds':p['eta_seconds']}),flush=True)
    for idx,row in result.iterrows():
        if not control(): save(); break
        uid=str(row['candidate_id']); started=time.perf_counter(); errors=[]
        if not uid or any(x in uid for x in '/\\:') or '..' in uid: raise ValueError('非法候选ID')
        scores=row.get('grid_scores','[]')
        try:
            arr=json.loads(scores) if isinstance(scores,str) else scores
            if len(arr):
                mp=maps/(uid+'.png')
                if not mp.exists(): _heatmap(video,row,mp,cfg)
                result.loc[idx,'heatmap_path']=str(mp)
        except Exception as exc: errors.append('heatmap: '+str(exc))
        if enable:
            start=max(0.,float(row['clip_start'])); end=float(row['clip_end']); key=(start,end)
            try:
                if end<=start: raise ValueError('片段时间范围无效')
                if key in cache: values=cache[key]
                else:
                    mode=cfg.get('export_mode','copy'); clip=clips/(uid+'.mp4'); temporary=clips/(uid+'.partial.mp4')
                    if mode not in ('copy','exact_lossless'): raise ValueError('未知export_mode')
                    seek=_preceding_keyframe(video,start) if mode=='copy' else start
                    if not clip.exists():
                        if shutil.disk_usage(out).free<128*2**20: raise OSError('剩余磁盘不足128MiB；停止写片段并保留分析数据')
                        command=[str(ffmpeg),'-nostdin','-hide_banner','-loglevel','error','-ss','%.9f'%seek,'-i',str(video),'-t','%.9f'%(end-seek),'-map','0:v:0','-an']
                        if mode=='copy': command+=['-c:v','copy','-avoid_negative_ts','make_zero']
                        else: command+=['-c:v','libx264','-preset',preset,'-crf',str(crf),'-threads',str(cfg.get('export_threads',2)),'-fps_mode','passthrough']
                        command+=['-movflags','+faststart','-y',str(temporary)]
                        if mode=='copy': _copy_stream(video,temporary,seek,end)
                        else: _run_ffmpeg(command,cfg)
                        temporary.replace(clip)
                    with av.open(str(clip)) as check:
                        stream=check.streams.video[0]; first=next(check.decode(stream),None)
                        if first is None: raise ValueError('导出片段无法解码')
                        duration=float(stream.duration*stream.time_base); codec=stream.codec_context.name; width,height=first.width,first.height
                    if mode=='copy':
                        actual_start,actual_end=_copied_timestamps(video,clip,seek,end)
                        if actual_start>start+.05 or actual_end<end-.1: raise ValueError('片段未覆盖请求的上下文范围')
                    else:
                        _,actual_start=_frame_at(video,start); actual_end=actual_start+duration
                    values=dict(clip_path=str(clip),actual_start=actual_start,actual_end=actual_end,exported_duration=actual_end-actual_start,export_status='ok',export_mode=mode,export_width=width,export_height=height,export_codec=codec,export_crf=crf if mode!='copy' else np.nan,extra_keyframe_context_seconds=max(0.,start-actual_start),timestamp_note='source compressed keyframe SHA256 + packet PTS span' if mode=='copy' else 'first source PTS + output duration')
                    if cfg.get('export_preview',False):
                        preview=clips/(uid+'.preview.mp4')
                        if not preview.exists():
                            _run_ffmpeg([str(ffmpeg),'-nostdin','-hide_banner','-loglevel','error','-i',str(clip),'-an','-vf','scale=640:360:force_original_aspect_ratio=decrease:force_divisible_by=2','-c:v','libx264','-preset','ultrafast','-crf','23','-pix_fmt','yuv420p','-threads','2','-movflags','+faststart','-y',str(preview)],cfg)
                        values.update(preview_path=str(preview),preview_note='H264 CRF23 preview only')
                    cache[key]=values
                for field,value in values.items(): result.loc[idx,field]=value
            except Exception as exc:
                result.loc[idx,'export_status']='error'; errors.append('clip: '+str(exc))
        result.loc[idx,'export_error']='; '.join(errors); result.loc[idx,'export_seconds']=time.perf_counter()-started
        with (out/'logs'/'clip_export.jsonl').open('a',encoding='utf-8') as handle:
            handle.write(json.dumps(dict(candidate_id=uid,status=result.loc[idx,'export_status'],error=errors,seconds=result.loc[idx,'export_seconds']),ensure_ascii=False)+'\n')
        done+=1; save(); update_progress()
    save(); return result
