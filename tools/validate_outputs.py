"""只验证已生成的真实输出；不写假结果、不计算真值指标。"""
import json,sys
from pathlib import Path
import av,numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def validate(folder):
 d=Path(folder); required=['config.json','video_info.json','activity_windows.csv','activity_curves.png','activity_map.png','candidate_windows.csv','strategy_comparison.csv','runtime_statistics.csv','review_candidates.csv','review_results.csv','summary.json','experiment_report.md','normalization_thresholds.json']
 for name in required: assert (d/name).is_file(),name
 s=json.loads((d/'summary.json').read_text(encoding='utf-8'));v=json.loads((d/'video_info.json').read_text(encoding='utf-8'))
 w=pd.read_csv(d/'activity_windows.csv');c=pd.read_csv(d/'candidate_windows.csv');r=pd.read_csv(d/'review_candidates.csv');comp=pd.read_csv(d/'strategy_comparison.csv')
 assert len(w)==s['windows'];assert np.isclose(w.start.iloc[0],0);assert np.isclose(w.end.iloc[-1],s['analysis_seconds'])
 assert np.allclose(w.start.iloc[1:],w.end.iloc[:-1]);assert not w.window_id.duplicated().any()
 valid=w.loc[w.valid.astype(bool)];effective=valid.duration.sum()
 assert np.isclose(effective,s['valid_seconds'])
 for (method,budget),g in c.groupby(['method','budget']):
  assert not g.window_id.duplicated().any();assert set(g.window_id)<=set(valid.window_id)
  assert (g.end-g.start).sum()<=budget*effective+1e-7
 assert (comp.coverage_ratio<=comp.budget+1e-7).all()
 assert not r.candidate_id.duplicated().any()
 cfg=json.loads((d/'config.json').read_text(encoding='utf-8'))
 for category,g in r.groupby('category'):
  assert not g.window_id.duplicated().any()
  assert len(g)<=cfg.get('random_review_count',20) if category=='RANDOM' else len(g)<=cfg.get('review_count',20)
 if cfg.get('export_clips',True):
  assert (r.export_status=='ok').all(),r.export_error.tolist()
  assert (r.actual_start<=r.clip_start+.05).all()
  assert (r.actual_end>=r.clip_end-.1).all()
  for file in r.clip_path.unique():
   assert Path(file).is_file()
   with av.open(file) as check:
    st=check.streams.video[0];first=next(check.decode(st))
    assert (first.width,first.height)==(v['width'],v['height'])
 for file in r.heatmap_path.dropna().unique():
  if file: assert Path(file).is_file()
 stat=Path(v['path']).stat();assert stat.st_size==v['fingerprint']['size'] and stat.st_mtime_ns==v['fingerprint']['mtime_ns']
 return dict(experiment=d.name,windows=len(w),valid_seconds=effective,budget_checks='passed',review_records=len(r),unique_clips=r.clip_path.nunique() if len(r) else 0,source_unchanged=True)
if __name__=='__main__':
 for arg in sys.argv[1:]:
  report=validate(arg);print(json.dumps(report,ensure_ascii=False))
  (Path(arg)/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
