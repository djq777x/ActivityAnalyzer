"""只读索引真实视频；优先从 PyAV 容器读取时间和编码元信息。"""
from pathlib import Path
from fractions import Fraction
import re
import av

EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.ts', '.m4v', '.dav'}

def probe_video(path):
    p = Path(path).resolve()
    match = re.search(r'(?P<camera>[A-Za-z]\d+)[_-]?(?P<date>\d{8})?', p.stem)
    with av.open(str(p)) as container:
        stream = container.streams.video[0]
        duration = float(stream.duration * stream.time_base) if stream.duration is not None else (float(container.duration / av.time_base) if container.duration else None)
        fps = float(stream.average_rate or stream.guessed_rate or 0)
        if duration is None or duration <= 0:
            raise ValueError('无法确定视频有效时长: ' + str(p))
        return dict(path=str(p), name=p.name, video_name=p.name,
                    camera=match.group('camera') if match else 'unknown',
                    camera_id=match.group('camera') if match else 'unknown',
                    date=(match.group('date') or '') if match else '',
                    duration=duration, fps=fps, width=stream.codec_context.width,
                    height=stream.codec_context.height, codec=stream.codec_context.name, container_format=container.format.name,
                    pixel_format=stream.codec_context.format.name if stream.codec_context.format else None,
                    frame_count=stream.frames, time_base=str(stream.time_base),
                    start_time=float((stream.start_time or 0) * stream.time_base),
                    size_bytes=p.stat().st_size)

def index_videos(root):
    result = []
    for p in sorted(Path(root).rglob('*')):
        if p.is_file() and p.suffix.lower() in EXTENSIONS:
            try:
                result.append(probe_video(p))
            except Exception as exc:
                result.append(dict(path=str(p), name=p.name, video_name=p.name, camera='unknown', camera_id='unknown', date='', error=str(exc)))
    return result
