"""Read-only audit and separate query, oracle and observation stores."""
import sys,hashlib,pickle
from pathlib import Path
sys.path.insert(0,str(Path('../sheep_decision_v3/src').resolve()))
from sim import *
from checks import fingerprint
from audit import audit
D=Path('private')
ref=json.loads((P/'00_audit/runtime.json').read_text())['hashes']
assert fingerprint()==ref
cfg4=json.loads(Path('locked.json').read_text())
m=pd.read_csv(H/'source_mapping.csv').set_index('video')
inputs={};obs={};oracle={};manifest=[];facts=[];groups=[];seq=0
for v in vs:
 p=V/(v+'.mp4')
 assert (L/(v+'.npy')).exists()
 d=audit(p.name); t=pts(p)
 with np.load(L/(v+'.npz')) as z:
  md=json.loads(str(z['meta']))
  assert md['fingerprint']==m.loc[v].sha256==d['sha256'] and np.array_equal(t,z['raw'])
 probe=[str(Path(ff).with_name('ffprobe.exe')),'-v','error','-select_streams','v:0','-of','json']
 args=['-show_frames','-show_entries','frame=best_effort_timestamp_time'] if v==bad else ['-show_entries','packet=pts_time']
 a=np.sort([float(next(iter(x.values()))) for x in json.loads(subprocess.check_output(probe+args+[str(p)]))['frames' if v==bad else 'packets']])
 assert np.allclose(a-a[0],t,atol=1e-6,rtol=0)
 files=lib(v); digest=hashlib.sha256()
 for i,r in files.items():
  digest.update((L/v/f'{i}.json').read_bytes())
  assert r['runtime']['frames']==sum((t>=5*i)&(t<5*i+5))
  assert all(x['window_id']==i and 5*i-1e-6<=x['start_s']<x['end_s']<=5*i+5.000001 for x in r['preds'])
 mask=[i for i in range(120) if np.diff(np.r_[5*i,t[(t>=5*i)&(t<5*i+5)],5*i+5]).max()>.200001]
 assert sorted(files)==sorted(set(range(120))-set(mask))
 manifest.append(dict(**d,mask=mask,windows=len(files),no_class=sum(not r['preds'] for r in files.values()),cache=digest.hexdigest(),features=sha(L/(v+'.npz')),index_s=md['total_s'],roi_error=md['roi_reverse_error']))
 roi,=[r['id'] for r in project['rois'] if r['camera']==v[:3]]
 for q in cats:
  seq+=1;uid='Q%02d'%seq; e=source(v,q);g=gt(v,q)
  qs=[r for r in project['events'] if r['video']==videos[p.name]['id'] and r['class']==q]
  reason='invalid windows' if mask else 'visibility' if any(r['visibility']!='clear' for r in qs) else ''
  groups.append(dict(group=uid,video=v,camera=v[:3],roi=roi,behavior=q,start=0,end=600))
  facts.append(dict(group=uid,events=g,raw=len(qs),valid=len(events(v,q)),excluded=reason))
  inputs[uid]=dict(cam=v[:3],val=folds.loc[v[:3]].val,q=q,ok=list(files),rule=frozen(v,q),score=e.s,clip=e.c,index=md['total_s'],
    orders={b:{k:ids(v,q,len(files)*b//100,n) for k,n in [('T','TES-V2'),('V3U','Uniform')]} for b in cfg4['percent']})
  obs[uid]={i:(unit(v,q,i),bool(r['preds']),r['runtime']['frames'],r['runtime']['behavior_calls'],evidence(r['preds'],q),tuple((x['start_s'],x['end_s']) for x in r['preds'])) for i,r in files.items()}
  oracle[uid]={i:(tuple((max(a,i*5),min(b,i*5+5),1.) for a,b in g if a<i*5+5 and b>i*5),True,0,0,(),()) for i in files}
 print(v,len(files),mask,flush=True)
pd.DataFrame(manifest).to_csv(D/'inventory.csv',index=False)
pd.DataFrame(manifest).groupby('camera').agg(videos=('video','size'),valid=('windows','sum'),missing=('no_class','sum'),gap=('max_gap','max'),roi_error=('roi_error','max'),index_s=('index_s','mean')).to_csv('summary/audit.csv')
for name,value in dict(inputs=(inputs,kernel),observed=obs,ideal=oracle).items():
 (D/(name+'.pkl')).write_bytes(pickle.dumps(value))
(D/'facts.json').write_text(json.dumps(facts))
with (D/'queries.jsonl').open('w',encoding='utf8') as out:
 for x in groups:
  for j,txt in zip('ABCD',['有没有羊在{}？','找一段能看清{}的证据','有羊{}的时间占多少？','{}的两分钟高峰及前后半段变化？']):
   print(json.dumps(dict(**x,question_id=x['group']+j,task=j,text=txt.format(dict(eating='采食',walking='行走',standing='站立',lying='卧躺')[x['behavior']])),ensure_ascii=False),file=out)
print('verified',len(ref),sum(x['valid'] for x in facts))
