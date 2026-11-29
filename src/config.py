"""可复现配置；不包含任何场景或摄像头绑定。"""
import json
from pathlib import Path
import yaml
DEFAULT = dict(video_root=r'E:\djq\JIANKONG', observation_fps=5.0, width=640, height=360,
 window_seconds=5.0, grid_rows=8, grid_cols=8, topk=3, motion_threshold=15,
 gaussian_kernel=5, budgets=[.05,.10,.20,.40], seed=42, roi=None,
 methods=['global','local','flow','fusion'], q_low=.30, q_high=.75,
 normalization_quantiles=[.05,.95], fusion_global_weight=.5,fusion_local_weight=.5,
 review_count=20, random_review_count=20, context_seconds=3.0, export_clips=True,
 clip_crf=0, clip_preset='ultrafast', min_window_coverage=.8, max_sample_gap_factor=1.6,
 interference_threshold=.2, cv_threads=2, decode_threads=4,
 source_previously_used_for_training=None, research_scope='Exploratory prototype; not an independent final thesis test')
def load_config(filename=None):
 c=DEFAULT.copy()
 if filename:
  if isinstance(filename,dict): c.update(filename)
  else:
   with open(filename,encoding='utf-8-sig') as f: c.update(yaml.safe_load(f) or {})
 for k in ['observation_fps','width','height','window_seconds','grid_rows','grid_cols','topk']:
  if not isinstance(c[k],(int,float)) or c[k]<=0: raise ValueError(k+' must be positive')
 if c['grid_rows']>c['height'] or c['grid_cols']>c['width']: raise ValueError('grid exceeds resolution')
 if any(not 0<b<=1 for b in c['budgets']): raise ValueError('budgets must be in (0,1]')
 if not 0<=c['q_low']<c['q_high']<=1: raise ValueError('invalid quantiles')
 if not 0<c['min_window_coverage']<=1: raise ValueError('invalid min_window_coverage')
 if not set(c['methods'])<= {'global','local','flow','fusion'} or not c['methods']: raise ValueError('invalid methods')
 return c
