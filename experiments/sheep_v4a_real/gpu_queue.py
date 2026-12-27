from common import *
import subprocess
def call(task,v,*args):
 print(v,task,args,flush=True)
 cmd=[sys.executable,'-B','-u','-X','utf8','gpu.py',task,v,*map(str,args)]
 with (D/'gpu.log').open('a') as f:
  code=subprocess.call(cmd,stdout=f,stderr=f)
 if code:raise RuntimeError((task,v,code))
if __name__=='__main__':
 v=sorted(questions()[u]['video'] for u in questions())[0]
 if not (D/'prescan.json').exists():call('index',v)
 for task in ('Uadd','L','Tadd'):
  if not (D/f'online_{task}.json').exists():call(task,v)
 for video,g in pd.read_csv(D/'sample.csv').groupby('v'):
  missing=[i for i in g.i if not (D/f'check_{video}_{i}.json').exists()]
  if missing:call('sample',video,*missing)
