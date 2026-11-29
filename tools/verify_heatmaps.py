"""核实代表帧实际PTS，新增已核验热力图目录，保留原实验图像和人工字段。"""
import sys,json,time,hashlib,os
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.candidate_exporter import _heatmap

def verify(directory):
 out=Path(directory);cfg=json.loads((out/'config.json').read_text(encoding='utf-8'));info=json.loads((out/'video_info.json').read_text(encoding='utf-8'))
 r=pd.read_csv(out/'review_candidates.csv');destination=out/'heatmaps_verified';destination.mkdir(exist_ok=True);started=time.perf_counter();cache={};evidence=[]
 for idx,row in r.iterrows():
  key=int(row.window_id)
  if key not in cache:
   target=destination/('window_%06d.png'%key)
   if not target.exists():_heatmap(info['path'],row,target,cfg)
   actual=json.loads(target.with_suffix('.json').read_text(encoding='utf-8'))
   assert row.start<=actual['actual_frame_time']<row.end
   cache[key]=(str(target),actual);evidence.append(actual)
  target,actual=cache[key];r.loc[idx,'heatmap_path']=target;r.loc[idx,'heatmap_frame_time']=actual['actual_frame_time']
 r.to_csv(out/'review_candidates.csv',index=False,encoding='utf-8-sig')
 result=pd.read_csv(out/'review_results.csv',keep_default_na=False)
 for col in ['heatmap_path','heatmap_frame_time']: result[col]=result.candidate_id.map(r.set_index('candidate_id')[col])
 result.to_csv(out/'review_results.csv',index=False,encoding='utf-8-sig')
 data=dict(verified=True,unique_windows=len(cache),seconds=time.perf_counter()-started,frames=evidence,source_sha256=hashlib.sha256((Path(__file__).resolve().parents[1]/'src/candidate_exporter.py').read_bytes()).hexdigest(),note='Authoritative heatmap_path points to heatmaps_verified; original heatmaps retained. Postprocessing time separate from initial pipeline runtime.')
 (out/'heatmap_verification.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in data.items() if k!='frames'},ensure_ascii=False),flush=True)
if __name__=='__main__':
 for directory in sys.argv[1:]: verify(directory)
