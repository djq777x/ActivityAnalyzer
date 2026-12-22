"""Tabulate counterfactual differences from frozen lists without changing decisions."""
from choose import *
def read(n):return pd.read_csv(O/(n+'.csv'))
def main():
 p=read('plans')
 pairs=p.pivot(index=['video','camera','task','budget'],columns='method',values='ids').reset_index()
 for col in methods:
  pairs[col]=pairs[col].map(lambda x:set(map(int,x.split())))
 rows=[]
 for b,g in pairs.groupby('budget'):
  s=p[(p.budget==b)&(p.method=='TES-V2')]
  rows.append(dict(budget=b,queries=len(g),same_uniform=sum(g['Uniform']==g['TES-V2']),same_ablation=sum(g['TES-noSub']==g['TES-V2']),swapped_vs_ablation=sum(len(a-d) for a,d in zip(g['TES-V2'],g['TES-noSub'])),all_uniform=sum(s.uniform_k==s.k),H=s.H.mean(),J=s.J.mean(),mean_greedy=(s.k-s.uniform_k).mean(),min_greedy=(s.k-s.uniform_k).min(),max_greedy=(s.k-s.uniform_k).max()))
 save('selection_changes',rows)
 rt=read('runtime')
 boot=D/'cache/verified_load.json'
 if not boot.exists():boot=D/'cache/setup.json'
 info=json.loads(boot.read_text());assert info['code']==sha(D/'extract.py')
 setup=info['setup_s']
 runt=[]
 for (m,b),g in p.groupby(['method','budget']):
  tc=rt.clip_s.sum() if m not in ('Uniform','Motion') else 0
  tm=rt.motion_s.sum() if m in ['TES-V2','TES-noSub','Motion'] else 0
  other=(rt.total_s-rt.clip_s-rt.motion_s).sum()
  warm=tc+tm+other+g.decision_ms.sum()/1000
  runt.append(dict(method=m,budget=b,decision_total_ms=g.decision_ms.sum(),mean_query_ms=g.decision_ms.mean(),mean_shared_precompute_s=(tc+tm+other)/len(rt),motion_s=tm,clip_visual_s=tc,combined_decode_wait_s=other,setup_s=setup if tc else 0,estimated_shared_s=warm+(setup if tc else 0),estimated_one_query_s=(warm-g.decision_ms.sum()/1000)/len(rt)+g.decision_ms.mean()/1e3))
 save('efficiency',runt)
 meta=dict(source='83ea7c37b0191d4c3238d51fc58db3537fe04066',strategy='tes_sampler_v2_math V2 / HJExtension',source_sha256={p.name:sha(p) for p in list(D.glob('*.py'))+list(D.glob('*.json'))},setup=info,seconds=600,offset_s=0,window_s=5,step_s=5,limits=[12,24,48],main_limit=24,short_s=5,motion_hz=5,clip_offsets=[.5,2.5,4.5],valid_min_motion_samples=20,max_pts_gap_s=.2,feature_size=[640,360],tracking='not run',network='not trained',camera_order=['D01','D02','D03','D07','D15','D16'],planned_seeds=[42,43,44],deterministic_sampling=True,bootstrap=dict(unit='video',n=5000,seed=42))
 (O/'config.json').write_text(json.dumps(meta,indent=2))
 for n in ['selection_changes','runtime']:
  a=read(n)
  if n=='runtime':print(a[['nframes','motion_s','clip_s','total_s','valid']].sum(),a.peak_mib.max(),a.max_gap.max(),a.roi_reverse_error.max())
  else:print(a.round(4).to_string(index=False))
if __name__=='__main__':main()
