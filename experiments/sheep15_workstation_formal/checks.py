from environment import *
import ast,platform,importlib.metadata as md
def fingerprint():
 root=Path(c['model_root'])
 files=[root/n for n in [c['det'],c['behavior'],'01_detect_track.py','02_build_multimodal_features.py','03_label_behavior_windows.py','04_train_RA_TMFNet_ablation.py','ultralytics/nn/modules/head.py','ultralytics/cfg/models/rt-detr/rtdetr-p2-AQQS.yaml','ultralytics/cfg/trackers/bytetrack.yaml','ultralytics/trackers/byte_tracker.py','behavior_formal/behavior_ablation_ra_tmfn/feature_standardization.json']]
 files += [Path(c['research'])/'experiments/tes_sampler_behavior_integration/run_behavior_frozen.py',A/'live_tool.py',J,Path(os.path.expandvars(c['clip'])),Path(ff),H/'protocol.json',H/'vision.py',H/'cheap.py',H/'source_mapping.csv']
 files += [H.parent/'sheep15_laptop'/n for n in ['v2.json','motion.json','prompts.json','choose.py','math_sampling.py','masked.py']]
 hashes={f.name:sha(f) for f in files}
 assert hashes['best.pt']=='d5a921de4738ea7c76d24ba4e49d14e863b8f52bbc2ef529d02d03b1d6a71224'
 assert hashes['best_model.pt']=='4a9949862a374725683f398b6c6bc2eabf7520e624fd62bd5995a523cc70568e'
 return hashes
def lock():
 file=H/'fingerprint.json'
 z=fingerprint()
 if file.exists():assert z==json.loads(file.read_text()),'Changed assets. Use a new output directory.'
 else:file.write_text(json.dumps(z,indent=2))
 for u in pd.read_csv('source_mapping.csv').itertuples():
  with np.load(L/(u.video+'.npz')) as t:
   assert json.loads(str(t['meta']))['fingerprint']==u.sha256
   assert np.array_equal(t['raw'],pts(V/(u.video+'.mp4')))
def prepare():
 lock()
 import torch
 versions=dict(python=platform.python_version(),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,**{k:md.version(k) for k in ['numpy','scipy','pandas','torch','torchvision','matplotlib','timm']})
 (H/'versions.json').write_text(json.dumps(versions,indent=2))
 meta=[];diff=[]
 old=pd.read_csv(O/'cheap_scores.csv')
 for n in sorted(videos):
  v=n[:-4]
  with np.load(L/(v+'.npz')) as data:
   meta.append(json.loads(str(data['meta'])))
   for i in range(0,120,10):
    if not valid(v)[i]:continue
    r=old[(old.video==v)&(old.window==i)].iloc[0]
    diff.append(dict(video=v,window=i,dG=abs(data['G'][i]-r.G),dL=abs(data['L'][i]-r.L),dCLIP=np.abs(data['clip'][i]-r[tasks].to_numpy(dtype=float)).mean()))
 pd.DataFrame(meta).to_csv('cheap_runtime.csv',index=False);pd.DataFrame(diff).to_csv('feature_audit.csv',index=False)
 audit=[]
 for e in project['events']:
  assert e['reviewed'] and e['visibility']=='clear' and e['confidence']=='high'
  v,=[v[:-4] for v in videos if videos[v]['id']==e['video']]
  audit.append(dict(video=v,target=e['class'],touch=int(e['start']==0 or e['end']==600),events=1,excluded=int(v==bad and e['start']<460 and e['end']>450)))
 pd.DataFrame(audit).groupby(['video','target']).sum().to_csv('label_statistics.csv')
 d=pd.read_csv('sampling.csv');f=pd.read_csv('folds.csv').set_index('test')
 pairs=[]
 for (v,q,k),g in d.groupby(['video','task','k']):
  h=g[g.seed==0].set_index('method')
  for m,b in [('TES-V2','TES-noSub'),('TES-V2','Uniform'),(f.loc[v[:3],'method'],'TES-V2')]+[('sub_'+str(r),'top_'+str(r)) for r in conf['ratios'][:-2]]:
   x,y=h.loc[m],h.loc[b]
   a1,a2=[ast.literal_eval(z.ids) for z in [x,y]]
   assert len(set(a1))==len(set(a2))==k and valid(v)[a1+a2].all()
   if b=='TES-noSub' or b.startswith('top_'):assert a1[:x.kg]==a2[:x.kg]
   pairs.append(dict(video=v,task=q,k=k,method='validated' if b=='TES-V2' else m,ref=b,events=x.events,hit=x.hit,hit_ref=y.hit,short=x.short,short_hit=x.short_hit,changed=k-len(set(a1)&set(a2)),supported=q in cats))
 z=pd.DataFrame(pairs);z.to_csv('selection_differences.csv',index=False)
 d=d[d.seed>0].groupby(['method','k','seed'])[['hit','added','short_hit']].sum()
 d.groupby(level=[0,1]).agg(['mean','std','var']).to_csv('random_statistics.csv')
 print(pd.DataFrame(audit).sum(numeric_only=True));print(pd.DataFrame(diff).mean(numeric_only=True))
 print(z[(z.method=='validated')&z.supported].groupby('k')[['events','hit','hit_ref']].sum())
if __name__=='__main__':prepare()
