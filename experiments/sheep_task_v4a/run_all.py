"""Run from the experiment root in a fresh authorized checkout."""
import os,sys,subprocess
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_THREADING_LAYER='SEQUENTIAL',PYTHONUTF8='1')
for key in ('SHEEP_DATA','SHEEP_SRC','SHEEP_AGENT'):
 if not env.get(key) or not Path(env[key]).is_dir():raise ValueError(key)
for name in ['src/run.py','verify.py']:
 subprocess.run([sys.executable,'-B','-u','-X','utf8',name],env=env,check=True)
