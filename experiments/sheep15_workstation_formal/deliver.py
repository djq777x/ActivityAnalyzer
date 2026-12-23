"""Offline audit and distribution build. No source video, torch or credentials needed."""
from pathlib import Path
import ast,gzip,hashlib,itertools,json,re,zipfile
import pandas as pd
import numpy as np
H=Path(__file__).resolve().parent
def read(n):return pd.read_csv(H/(n+'.csv'))
def save(d,n):d.to_csv(H/(n+'.csv'),index=False)
def audit():
 d=read('sampling');w=read('windows');z=read('full_scan');u=read('training_summary')
 assert len(w)==1800 and w.valid.sum()==len(z)==1798
 ix=['video','window']
 t=w[w.valid].merge(z,on=ix,validate='one_to_one')
 assert len(t)==1798 and (t.frames_x==t.frames_y).all() and (t.frames_y==t.detector_calls).all()
 assert (z.calls==z.behavior_calls).all()
 assert len(u)==len(u.drop_duplicates(['test','seed','variant']))==72
 assert len(read('causal_checks'))==540 and read('causal_checks').no_future_access.all()
 for f in read('folds').itertuples():
  assert len(set(f.train.split()+[f.test,f.val]))==6
 for r in d.itertuples():
  h=ast.literal_eval(r.ids)
  assert len(h)==len(set(h))==r.k and min(h)>=0 and max(h)<120
  if r.video=='D15_20260912184209':assert not set(h)&{90,91}
 s=d.groupby(['k','method','seed'])[['hit','events','short_hit','added','extras']].sum()
 pd.testing.assert_frame_equal(s,read('ratio_ablation').set_index(s.index.names)[s.columns].sort_index(),check_dtype=False)
 a=pd.read_csv(H/'raw_replay.csv.gz')
 b=a[(a.variant=='A2')&a.tes&(a.init=='TES')&(a.scope=='all')&(a.tol==.03)]
 q=read('stop_ablation');q=q[(q.variant=='A2')&q.tes&(q.init=='TES')&(q.scope=='all')&(q.tol==.03)]
 assert len(b)==16200 and (b.test==b.video.str[:3]).all()
 for r in q.itertuples():
  m=b[(b.k==r.k)&(b.rule==r.rule)&(b.task==r.task)]
  assert len(m)==r.n==180 and np.allclose([m.used.mean(),m.success.mean()],[r.windows,r.tsr],atol=1e-5)
  if r.task=='location':assert abs(2*m.tp.sum()/(m.pred.sum()+m.actual.sum())-r.tp_f)<1e-5
  if r.task=='count':assert abs(m.AE.mean()-r.mae)<1e-4
 x=pd.read_csv(H/'counterfactuals.csv.gz')
 assert len(x)==22680 and x.i_true.notna().all()
 return x,b
def timing(trace,raw):
 videos=sorted(read('source_mapping').video)
 first=[next(v for v in videos if v.startswith(cam)) for cam in sorted({v[:3] for v in videos})]
 methods=['Uniform','TES','TES-A2-fixed','TES-A2-RIG','Full']
 keys=['video','target','task','k','method']
 df=pd.DataFrame(itertools.product(videos,['walking','standing','lying','eating'],['existence','count','location'],[24,12,48],methods),columns=keys)
 df['pilot']=df.video.isin(first)&(df.target=='walking')&(df.task=='existence')&(df.k==24)
 df['seed']=42
 z=read('online_timing') if (H/'online_timing.csv').exists() else pd.DataFrame(columns=keys+['wall'])
 matrix=df.merge(z[keys+['wall']],on=keys,how='outer',validate='one_to_one')
 assert len(matrix)==2700
 interrupted=(matrix.video=='D03_20260910194114')&matrix.pilot&(matrix.method=='Full')
 matrix['status']=np.select([matrix.wall.notna(),interrupted,matrix.pilot],['measured','interrupted_by_request','paused_by_request'],default='outside_requested_scope')
 save(matrix,'completion_matrix')
 if z.empty:return '尚无实测。'
 sampling=read('sampling')
 paths=[]
 for r in z.itertuples():
  h=ast.literal_eval(r.windows)
  assert len(h)==r.used==len(set(h)) and r.frames==r.detector_calls
  if r.method=='Full':
   v=read('windows');ref=v[(v.video==r.video)&v.valid].window.tolist()
  elif r.method in ['Uniform','TES']:
   m=sampling[(sampling.video==r.video)&(sampling.task==r.target)&(sampling.k==r.k)&(sampling.method==('TES-V2' if r.method=='TES' else 'Uniform'))]
   ref=ast.literal_eval(m.ids.item())
  else:
   t=trace[(trace.video==r.video)&(trace.task==r.task)&(trace.target==r.target)&(trace.k==r.k)&(trace.seed==42)].sort_values('step')
   ref=list(ast.literal_eval(t.observed.iloc[0]))+t.loc[t.before_stop|(r.method=='TES-A2-fixed'),'action'].tolist()
  paths.append(h==ref)
 z['same_as_offline_windows']=paths
 z['warm_vision_per_window_s']=(z.vision_wall_s-z.first_window_s)/(z.used-1)
 z['camera']=z.video.str[:3]
 z['cheap_decoded_frames']=z.video.map(read('source_mapping').set_index('video').pts_count).where(z.method.str.startswith('TES'),0)
 save(z,'online_verified')
 good=z.groupby(keys[:-1]).filter(lambda m:len(m)==5)
 note=f'单 GPU，种子 42。已完成 {len(z)}/2700 组独立冷启动请求，首批完成 {matrix.loc[matrix.pilot,"wall"].count()}/30。逐项缺项见 completion_matrix.csv。与冻结离线轨迹完全同序 {sum(paths)}/{len(z)}，相同已选窗下聚合预测区间与建库结果完全一致 {int(z.equal_intervals.sum())}/{len(z)}。'
 if len(z)==14 and matrix.loc[matrix.pilot,"wall"].count()==14:
  note+='\n\n按要求暂停。D01 和 D02 各完成五种方法，D03 完成四种。D03 全扫描运行中停止，不纳入耗时或准确率。D07、D15、D16 未启动，其他预算及查询不在本次在线交付范围。原始逐题记录见 [online_timing.csv](online_timing.csv)，核验见 [online_verified.csv](online_verified.csv)。\n\n|机位|策略|精细窗|检测帧|行为调用|墙钟秒|强制有无判断正确|\n|---|---|---:|---:|---:|---:|---|\n'
  for r in z.sort_values(['video','method']).itertuples():
   note+=f"|{r.camera}|{r.method}|{r.used}|{int(r.frames)}|{int(r.behavior_calls)}|{r.wall:.2f}|{'是' if r.success else '否'}|\n"
  note+='\n三个机位都跑完的四种稀疏方法可做同题比较。联合停止三题都只用了 12 窗，平均 155.31 秒，Uniform 为 164.73 秒。D01 上联合停止更慢且判断错误，D02、D03 上更快且两者都正确。没有证据支持跨机位稳定优势。\n\n![两组完整配对的单题实测](figures/online_24.png)\n'
 if good.empty:return note+' 暂无完整配对组。'
 rows=[]
 for (k,m),g in good.groupby(['k','method']):
  y=good[(good.method=='Full')&(good.k==k)]
  rows.append(dict(k=k,method=m,n=len(g),mean_s=g.wall.mean(),sd_s=g.wall.std(),median_s=g.wall.median(),minimum=g.wall.min(),maximum=g.wall.max(),full_over_method=y.wall.sum()/g.wall.sum(),correct=int(g.success.sum()),**g[['used','load_s','cheap_s','seek_s','vision_wall_s','plan_s','answer_s','peak_mb','first_window_s','warm_vision_per_window_s','frames','behavior_calls']].mean().to_dict()))
 save(pd.DataFrame(rows),'online_summary')
 note+='\n\n只汇总五方法均完成的相同问题。首批按每机位文件名字典序第一片，Walking 有无，20% 上限。每项新建进程，无精细及低成本特征复用。倍数为相同问题 Full 总秒数除以该法总秒数。正确数按强制二分类或任务达标统计。\n\n|预算|方法|问题数|平均窗|低成本秒|寻址解码秒|墙钟均值±标准差（秒）|中位秒|Full/本法|达标数|\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
 for a in rows:
  note+='|{:.0%}|{}|{}|{:.2f}|{:.2f}|{:.2f}|{:.2f} ± {:.2f}|{:.2f}|{:.2f}|{}|\n'.format(a['k']/120,a['method'],a['n'],a['used'],a['cheap_s'],a['seek_s'],a['mean_s'],a['sd_s'],a['median_s'],a['full_over_method'],a['correct'])
 return note
def package():
 files=[p for p in H.iterdir() if p.is_file() and (p.suffix in ['.py','.md','.csv','.cmd'] or p.name.endswith('.csv.gz') or p.name in ['protocol.json','versions.json','fingerprint.json','.gitattributes','.gitignore'])]
 files+=[p for p in (H/'figures').iterdir() if p.suffix in ['.png','.pdf']]
 out=H/'Sheep15_Workstation_results.zip'
 hashes={}
 with zipfile.ZipFile(out.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED,compresslevel=6) as f:
  for p in sorted(files):
   n=p.relative_to(H).as_posix();b=p.read_bytes()
   if p.suffix not in ['.png','.pdf']:
    data=gzip.decompress(b) if n.endswith('.gz') else b
    assert not re.search(rb'(?i)(?:\b[a-z]:[\\/]|gh[pousr]_[A-Za-z0-9]{25}|github_pat_\w{15}|password\s*=|api_key\s*=)',data),n
   hashes[n]=hashlib.sha256(b).hexdigest();f.writestr(n,b)
  f.writestr('SHA256SUMS.txt',''.join(f'{s}  {n}\n' for n,s in hashes.items()))
 with zipfile.ZipFile(out.with_suffix('.tmp')) as f:
  assert f.testzip() is None and all(hashlib.sha256(f.read(n)).hexdigest()==s for n,s in hashes.items())
 out.with_suffix('.tmp').replace(out)
 print(len(files),out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
if __name__=='__main__':
 note=timing(*audit())
 shared=(H/'shared_summary.md')
 template=(H/'findings.md').read_text('utf8')
 (H/'report.md').write_text(template+'\n\n## 真实按需执行进度与结果\n\n'+note+'\n\n'+(shared.read_text('utf8') if shared.exists() else '多问题共享预处理尚未实测。')+'\n',encoding='utf8')
 package()
