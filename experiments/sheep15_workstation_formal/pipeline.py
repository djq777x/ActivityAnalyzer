from vision import *
def call(name,*args):
 with open(H/(name+'.log'),'a',encoding='utf8') as out:
  subprocess.run([sys.executable,'-B','-u','-X','utf8',str(H/(name+'.py')),*args],stdout=out,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':
 if '--wait' in sys.argv:
  while len(list(L.glob('*/done')))<15:
   if 'Traceback' in (H/'fine.log').read_text('utf8',errors='ignore') and time.time()-(H/'fine.log').stat().st_mtime>120:raise RuntimeError('inspect fine.log')
   time.sleep(20)
 else:
  call('verify_pts');call('audit')
  if (H/'fingerprint.json').exists():
   from checks import fingerprint
   assert fingerprint()==json.loads((H/'fingerprint.json').read_text()),'Changed input or model. Use a new experiment folder.'
  call('cheap');call('verify_pts');call('audit');call('sample');call('checks');call('vision')
 for stage in ['environment','learn_sheep','replay','results','diagnostics','boundary','value_audit']:
  print(stage,flush=True);call(stage)
 if '--offline' not in sys.argv:call('online','--pilot')
 call('plots')
 call('deliver')

