from pathlib import Path
import os,json,sys,pickle,random,hashlib,time
import numpy as np,pandas as pd
D=Path('private');S=Path('summary')
D.mkdir(exist_ok=True);S.mkdir(exist_ok=True)
V=Path(os.environ['SHEEP_DATA']);A=Path(os.environ['SHEEP_AGENT'])
SRC=Path(os.environ['SHEEP_SRC']);L=SRC/'local'
OLD=Path(os.environ['SHEEP_V4A']);B=Path('../sheep_task_v4a').resolve()
cfg=json.loads(Path('config.json').read_text())
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for x in iter(lambda:f.read(2**20),b''):h.update(x)
 return h.hexdigest()
def get(name):
 assert name in ('inputs','observed')
 f=OLD/'private'/(name+'.pkl')
 assert digest(f)==json.loads((OLD/'frozen.json').read_text())['private/'+f.name]
 return pickle.loads(f.read_bytes())
def save(d,n):d.to_csv(S/(n+'.csv'),index=False,float_format='%.10g')
# V4A policy is pure on import apart from reading its own configuration.
from contextlib import contextmanager
@contextmanager
def cwd(folder):
 old=os.getcwd()
 try:os.chdir(folder);yield
 finally:os.chdir(old)
with cwd(B):
 sys.path.insert(0,str(B/'src'))
 import policy as p
 sys.path.pop(0)
assert digest(B/'src/policy.py')==json.loads((B/'protocol_hashes.json').read_text())['src/policy.py']
def questions():
 return {x['group']:x for x in map(json.loads,(OLD/'private/queries.jsonl').read_text().splitlines()) if x['task']=='B'}
