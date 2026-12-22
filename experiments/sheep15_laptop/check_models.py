"""Read-only compatibility checks for workstation assets. Does not import or alter the detector."""
import argparse,zipfile,pickletools,hashlib,ast
from pathlib import Path
import torch
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inspect(weights,detector,experiments):
 det=weights/'best.pt';act=weights/'best_model.pt'
 with zipfile.ZipFile(det) as z:
  ops=list(pickletools.genops(z.read(next(n for n in z.namelist() if n.endswith('/data.pkl')))))
 symbols=[a for k,a,i in ops if k.name=='GLOBAL' and 'ultralytics.nn.modules.head ' in a]
 print('checkpoint',sha(det),symbols)
 mod=detector/'ultralytics/nn/modules/head.py'
 classes=[c.name for c in ast.walk(ast.parse(mod.read_text(encoding='utf-8-sig'))) if isinstance(c,ast.ClassDef)] if mod.exists() else []
 print('decoder declarations',[n for n in classes if n.startswith('RTDETR')])
 active=all(n.split()[-1] in classes for n in symbols) and bool(symbols)
 print('AQQS declared',active)
 w=torch.load(act,map_location='cpu',weights_only=True)
 print('behavior',sha(act),w['classes'],w['config'],tuple(w['model_state_dict']['classifier.3.weight'].shape))
 for f in ('ultralytics/cfg/models/rt-detr/rtdetr-p2-AQQS.yaml','ultralytics/trackers/byte_tracker.py','ultralytics/cfg/trackers/bytetrack.yaml'):
  p=detector/f
  print(f,sha(p) if p.exists() else 'missing')
 for f in ('tes_sampler_behavior_integration/run_behavior_frozen.py','tes_sampler_behavior_integration/inference_protocol.json','tes_sampler_integration'):
  p=experiments/f
  print(f,p.exists())
  if p.exists() and f.endswith('.py'):
   print('matches expert.py',hashlib.sha256(p.read_text(encoding='utf8').encode()).hexdigest()=='c4eb199b6a37d32fe0251fb41ccccef8f83cc696328991380905c5abe6196ea1')
 print('This checks assets only. Verify preprocessing, imports and an actual forward pass before fine inference.')
if __name__=='__main__':
 parser=argparse.ArgumentParser()
 for k in ['weights','detector','experiments']:parser.add_argument('--'+k,type=Path,required=True)
 inspect(**vars(parser.parse_args()))
