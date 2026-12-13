"""Bounded MP4 exports, using relative packet presentation timestamps."""
import os,subprocess,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd

def mapping(video):
    path=video.parent/'video_mapping.csv'
    if not path.exists():return None
    d=pd.read_csv(path)
    d=d[d.video_id==video.stem]
    if not len(d):return None
    if len(d)!=1:raise ValueError('Nonunique transfer record')
    return d.iloc[0]

def mapped_pts(video,strict=False):
    r=mapping(video)
    if r is None:return None
    ff=Path(os.environ['TEG_FFMPEG'])
    probe=ff.with_name('ffprobe.exe')
    assert r.file==video.name and r.bytes==video.stat().st_size and Path(r.source).stem==video.stem
    assert str(r.all_relative_pts_match).lower()=='true' and r.source_rate==25
    data=json.loads(subprocess.check_output([str(probe),'-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height,nb_frames,duration,r_frame_rate:packet=pts_time','-of','json',str(video)]))
    stream=data['streams'][0]
    assert stream['codec_name']==r.codec=='hevc' and stream['width']==r.width==2560 and stream['height']==r.height==1440
    assert stream['r_frame_rate']=='25/1' and abs(float(stream['duration'])-r.duration)<.0001
    pts=np.sort(np.array([float(p['pts_time']) for p in data['packets']]))
    assert len(pts)==int(stream['nb_frames'])==r.frames and pts[0]==r.first_pts==0 and abs(pts[-1]-r.last_pts)<.00001
    assert 599.8<pts[-1]<600 and np.diff(pts).min()>0 and np.diff(pts).max()<.2
    if strict:
        opts=[str(ff),'-v','error','-xerror','-err_detect','explode','-i',str(video),'-map','0:v:0']
        first=subprocess.check_output(opts+['-frames:v','1','-f','hash','-hash','sha256','-']).decode().strip().split('=')[-1]
        assert first==r.first_frame_sha256
        text=subprocess.check_output(opts+['-fps_mode','passthrough','-progress','pipe:1','-f','null','-']).decode()
        assert int([line.split('=')[1] for line in text.splitlines() if line.startswith('frame=')][-1])==len(pts)
    return pts

def validate(video,folder):
    p=folder/'mapped_validation.json'
    digest=hashlib.sha256(video.read_bytes()).hexdigest()
    r=mapping(video)
    key=hashlib.sha256(r.to_json().encode()).hexdigest()
    if p.exists():
        old=json.loads(p.read_text())
        if old['sha256']==digest and old['mapping_key']==key:return
    pts=mapped_pts(video,True)
    result=dict(video_id=video.stem,sha256=digest,mapping_key=key,bytes=video.stat().st_size,frames=len(pts),first_s=float(pts[0]),last_s=float(pts[-1]),max_delta_s=float(np.diff(pts).max()),first_hash_match=True,strict_decode=True)
    p.write_text(json.dumps(result))
    print('Verified export',video.stem,len(pts),flush=True)
