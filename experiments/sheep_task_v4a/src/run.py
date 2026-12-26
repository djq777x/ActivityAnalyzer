from pathlib import Path
import sys,hashlib,subprocess,datetime,json
D=Path('private');D.mkdir(exist_ok=True);Path('summary').mkdir(exist_ok=True)
def log(s):
 msg=datetime.datetime.now().isoformat(timespec='seconds')+' '+s
 print(msg,flush=True)
 with open('progress.txt','a') as f:print(msg,file=f)
def call(name,*args):
 log('start '+name+' '+' '.join(args))
 subprocess.run([sys.executable,'-B','-u','-X','utf8','src/'+name+'.py',*args],check=True)
 log('pass '+name+' '+' '.join(args))
def freeze():
 files=list(Path('src').glob('*.py'))+[Path('locked.json'),D/'inventory.csv',D/'queries.jsonl',D/'gold.jsonl',D/'inputs.pkl',D/'observed.pkl',D/'ideal.pkl']
 data={str(p.as_posix()):hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n') if p.suffix=='.py' else p.read_bytes()).hexdigest() for p in sorted(files) if p.stem not in ('summarize','plots','review')}
 path=Path('frozen.json')
 if path.exists():assert json.loads(path.read_text())==data
 else:path.write_text(json.dumps(data,indent=2))
if __name__=='__main__':
 args=sys.argv[1:]
 if not args:
  assert not (D/'inventory.csv').exists(),'use clean checkout to preserve previous private run'
  for a in ('prepare','reference','tests'):call(a)
 freeze()
 for b in args or ['20','10','40']:
  if b!='20':assert (D/'stop20.csv.gz').exists()
  for a in ('policy','actions','score'):call(a,b)
 if not args:
  for a in ('summarize','plots','review'):call(a)
