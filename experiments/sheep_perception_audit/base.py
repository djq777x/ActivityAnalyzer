from pathlib import Path
import os,json,sys,hashlib,subprocess,random,math,gzip,time
import numpy as np,pandas as pd
D=Path('private');S=Path('summary')
for path in (D,S,D/'boxes',D/'media',D/'stills',D/'detail',D/'roi'):path.mkdir(parents=True,exist_ok=True)
A=Path(os.environ['SHEEP_AGENT']);H=Path(os.environ['SHEEP_SRC']);L=H/'local';V=Path(os.environ['SHEEP_DATA'])
old=Path(os.environ['SHEEP_V4A'])/'private'
R=Path('../sheep_v4a_real').resolve()
sys.path.insert(0,str(R))
cfg=json.loads((A/'config/teg.json').read_text(encoding='utf-8-sig'));ff=cfg['ffmpeg'];probe=str(Path(ff).with_name('ffprobe.exe'))
root=Path(cfg['model_root'])
names=['eating','standing','walking','lying']
cn=dict(zip(names,['采食','站立','行走','卧躺']))
bad=sorted(f.stem for f in V.glob('*.mp4'))[12]  # V13; alignment.py enforces hashes and exact gap windows
assert bad.startswith('D15')
def valid(v,i):return 0<=i<120 and not(v==bad and i in (90,91))
def sha(f):
 h=hashlib.sha256()
 with f.open('rb') as a:
  for b in iter(lambda:a.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def vids():return sorted(f.stem for f in V.glob('*.mp4'))
def pts(v):return np.load(L/(v+'.npy'))
def src(v):return V/(v+'.mp4')
def read(v,i):return json.loads((L/v/f'{i}.json').read_text())
def label(x):return x['pred'].lower().replace('feeding','eating')
def atoms(v,i):
 first=pts(v);first=first[np.searchsorted(first,i*5)]
 return [dict(q=label(x),id=int(x['track_uid'].split('/')[1]),i=i,a=5*i if abs(x['start_s']-first)<1e-6 else x['start_s'],b=x['end_s'],c=x['class_confidence']) for x in read(v,i)['preds']]
def gold():return json.loads((D/'scene.json').read_text())
def overlap(a,b,x,y):return max(0,min(b,y)-max(a,x))
def save(df,n):df.to_csv(S/(n+'.csv'),index=False,float_format='%.9g')
def jwrite(f,d):f.write_text(json.dumps(d,ensure_ascii=False,indent=1,default=float),encoding='utf8')
def boxes(v,i):return D/'boxes'/f'{v}_{i}.json.gz'
def readbox(v,i):
 with gzip.open(boxes(v,i),'rt') as f:return json.load(f)
def cases():return json.loads((D/'cases.json').read_text())
