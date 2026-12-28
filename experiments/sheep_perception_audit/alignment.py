from base import *
import torch,cv2
ref=json.loads(Path('../sheep_decision_v3/00_audit/runtime.json').read_text())['hashes']
f=next(V.glob('sheep_project*.json'));assert sha(f)==ref[f.name]
proj=json.loads(f.read_text(encoding='utf-8-sig'))
inv=pd.read_csv(old/'inventory.csv').set_index('video')
check=[root/cfg[x] for x in ['det','behavior']]+[root/'behavior_formal/behavior_ablation_ra_tmfn/feature_standardization.json',A/'live_tool.py',root/'ultralytics/cfg/trackers/bytetrack.yaml',root/'ultralytics/trackers/byte_tracker.py',Path(cfg['research'])/'experiments/tes_sampler_behavior_integration/run_behavior_frozen.py']+[root/n for n in ref if n.startswith(('01_','02_','03_','04_'))]
for p in check:assert sha(p)==ref[p.name],p.name
ck=torch.load(check[1],map_location='cpu',weights_only=True)
assert ck['classes']==['Feeding','Standing','Walking','Lying']
print('checkpoint',ck['classes'],ck['config'],ck.get('best_epoch'))
jwrite(S/'model_fingerprint.json',{x.name:ref[x.name] for x in check})
roi={r['camera']:r['points'] for r in proj['rois']}
assert len(set(json.dumps(x) for x in roi.values()))==6
jwrite(D/'geometry.json',roi)
mapping={x['filename']:x for x in proj['videos']}
assert sorted(mapping)==[v+'.mp4' for v in vids()] and len(mapping)==15
scene={};rows=[];preds=0
for n,v in enumerate(vids(),1):
 u=mapping[v+'.mp4'];cam=v[:3];r,=[x for x in proj['rois'] if x['camera']==cam]
 assert u['offset']==u['start']==0 and u['end']==600 and u['camera']==cam and sha(src(v))==inv.loc[v].sha256
 rev={x['class'] for x in proj['reviews'] if x['video']==u['id'] and x['roi']==r['id']}
 es=[x for x in proj['events'] if x['video']==u['id'] and x['class'] in names]
 assert set(names)<=rev and all(x['level']=='scene' and x['reviewed'] and x['roi']==r['id'] and 0<=x['start']<x['end']<=600 for x in es)
 scene[v]={q:[[x['start'],x['end']] for x in es if x['class']==q] for q in names}
 t=pts(v)
 a=json.loads(subprocess.check_output([probe,'-v','error','-select_streams','v:0','-show_entries','stream=width,height,codec_name,duration,avg_frame_rate,r_frame_rate,start_time,nb_frames:packet=pts_time','-of','json',str(src(v))]))
 info=a['streams'][0];raw=np.sort([float(x['pts_time']) for x in a['packets']])
 if v==bad:
  with (D/'decode.log').open('wb') as log:
   raw=np.array([float(x['best_effort_timestamp_time']) for x in json.loads(subprocess.check_output([probe,'-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time','-of','json',str(src(v))],stderr=log))['frames']])
 assert np.allclose(raw-raw[0],t,rtol=0,atol=1e-6)
 assert [info['width'],info['height']]==[r['width'],r['height']]==[2560,1440]
 poly=np.rint(np.array(roi[cam])*[2560,1440]).astype('int32')
 assert (poly>=0).all() and (poly<[2560,1440]).all()
 h=hashlib.sha256();times=[];no=0;nf=0;invalid=[]
 for i in range(120):
  local=t[(t>=5*i)&(t<5*i+5)]
  assert valid(v,i)==(np.diff(np.r_[5*i,local,5*i+5]).max()<=.200001)
  if not valid(v,i):invalid.append(i);continue
  buf=(L/v/f'{i}.json').read_bytes();h.update(buf);x=json.loads(buf)
  assert x['runtime']['frames']==len(local)==x['runtime']['detector_calls']
  nf+=len(local);no+=not x['preds']
  for y in x['preds']:
   prob=np.array(y['prob']);preds+=1
   assert y['window_id']==i and 5*i<=y['start_s']<y['end_s']<=5*i+5+1e-7
   assert names[prob.argmax()]==label(y) and np.isclose(prob.sum(),1) and abs(prob.max()-y['class_confidence'])<1e-6
   times.extend([y['start_s'],y['end_s']])
 assert h.hexdigest()==inv.loc[v]['cache']
 rows.append(dict(code='V%02d'%n,video=src(v).name,cam=cam,**info,fps_decoded=len(t)/float(info['duration']),decoded=len(t),first_pts=raw[0],last_relative=t[-1],max_gap=np.diff(t).max(),drift_at25=max(abs(t-np.arange(len(t))/25)),annotation=f.name,unit='second',origin='first video PTS',offset=0,roi=poly.tolist(),roi_fraction=cv2.contourArea(poly)/(2560*1440),scope='0-600',invalid=str(invalid),reviews=len(rev),events=len(es),frames=nf,no_output=no,pred_min=min(times,default=None),pred_max=max(times,default=None),sha256=sha(src(v))))
 print(v,len(t),no)
jwrite(D/'scene.json',scene)
a=pd.DataFrame(rows);a.to_csv(D/'data_alignment_audit.csv',index=False,encoding='utf-8-sig')
save(a.drop(columns=['video','annotation','roi','sha256']),'data_alignment_audit')
print('predictions',preds,'events',a.events.sum(),'boxes',len(proj['boxes']))
