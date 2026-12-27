"""Execute from a fresh local experiment directory."""
import os,sys,subprocess,time
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
env=dict(os.environ,PYTHONUTF8='1',OMP_NUM_THREADS='1',MKL_THREADING_LAYER='SEQUENTIAL')
def call(*args):
 print('start',*args,flush=True)
 subprocess.run([sys.executable,'-B','-u','-X','utf8',*args],check=True,env=env)
if __name__=='__main__':
 if 'SHEEP_V4A' not in env or not Path(env['SHEEP_V4A'],'private','observed.pkl').exists():raise FileNotFoundError('SHEEP_V4A private real observations required')
 if Path('private/paths20.pkl.gz').exists():raise FileExistsError('Use a fresh worktree')
 call('score_setup.py');call('audit.py')
 for b in ['20','10','40']:
  call('observe.py',b);call('score.py',b)
  if b=='20':call('observe.py',b,'pool');call('score.py','pool')
 call('summarize.py')
 if '--offline' not in sys.argv:
  call('gpu_queue.py');call('verify.py')
 call('finish.py')
