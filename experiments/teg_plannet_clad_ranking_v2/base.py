import sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
V1=ROOT.parent/'teg_plannet_clad_oracle_v1'
sys.path.insert(0,str(V1))
from evaluate_clad import *
from learn import objective,C
D=ROOT/'video_only' if os.getenv('VIDEO_ONLY')=='1' else ROOT
cache=D/'local';cache.mkdir(exist_ok=True,parents=True)
def save(rows,name):pd.DataFrame(rows).to_csv(D/(name+'.csv'),index=False,float_format='%.9g')
def read(path):return torch.load(path,map_location='cpu',weights_only=True)
if __name__=='__main__':
 smoke()
 data=dataset()
 assert len(data)==248
 for part in ['train','validation']:
  p=cache/(part+'.pt')
  if not p.exists():torch.save(build(data,part),p)
  z=read(p)
  assert all(torch.isfinite(x).all() for b in z.values() for x in b)
  print(part,[(n,len(b[0])) for n,b in z.items()])

