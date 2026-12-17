"""Bounded range recovery if whole archive transfer stalls."""
import subprocess as sp,hashlib,concurrent.futures,re
from pathlib import Path
root=Path('C:/CLAD_Experiment/datasets/CLAD')
url='https://archive.researchdata.leeds.ac.uk/254/2/videos.zip'
def get(a,b):
 cache=root/f'part_{a}_{b}.bin'
 if a+b>1023 and cache.exists():return cache.read_bytes(),None
 for j in range(6):
  r=sp.run(['curl.exe','-fsSL','--max-time','150','-D','-','--range',f'{a}-{b}',url],stdout=sp.PIPE)
  m=re.search(rb'(?i)content-range: bytes (\d+)-(\d+)/(\d+)',r.stdout)
  if m:
   first,last,total=map(int,m.groups())
   if first==a and last==min(total-1,b) and r.returncode==0:
    data=r.stdout[-(last-first+1):]
    if a==0:print(total,data[:4],flush=True)
    if a+b>1023:cache.write_bytes(data)
    return data,total
  print(r.returncode,len(r.stdout),m and m.groups(),flush=True)
 raise RuntimeError(a)
p=root/'videos.zip'
if not p.exists():
 n=get(0,1023)[1]
 chunk=256*1024
 with concurrent.futures.ThreadPoolExecutor(10) as pool:
  chunks=pool.map(lambda a:get(a,min(n-1,a+chunk-1))[0],range(0,n,chunk))
  data=b''.join(chunks)
 assert hashlib.sha256(data).hexdigest()=='71fdb6c614ecc4ad4afac10a55e1530cd3534011a571d3a5489897b0bd5312ce'
 if not p.exists():
  with p.open('xb') as f:f.write(data)
 print('validated',len(data))
