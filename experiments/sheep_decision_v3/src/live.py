from train import *
import cheap,vision,tempfile
from online import reader
def single(v,q,mode):
 torch.cuda.reset_peak_memory_stats()
 path0=V/(v+'.mp4');k=12;j=3;tick=time.perf_counter;begin=tick()
 z=private/(v+'-index.npz')
 if mode!='Uniform' and not z.exists():
  with tempfile.TemporaryDirectory() as tmp:
   cheap.C=cheap.R=Path(tmp)
   clip=cheap.setup();meta=cheap.scan(path0,clip)
   u=np.load(Path(tmp)/(v+'.npz'))
   np.savez(z,G=u['G'],L=u['L'],clip=u['clip'],info=json.dumps(dict(motion=meta['motion_s'],clip=meta['clip_s'],scan=meta['total_s'],setup=tick()-begin-meta['total_s'])))
   u.close();del clip
 if mode=='Uniform':
  data=(np.zeros(120),np.zeros(120),np.zeros((120,8)));cost=dict(clip=0,motion=0,scan=0,setup=0)
 else:
  u=np.load(z);cost=json.loads(str(u['info']));data=u['G'],u['L'],u['clip']
 timestamp=tick();net=predictor(v[:3],42,'N5') if mode=='N5' else None
 a=vision.load(path0)
 import live_tool
 live_tool.reader=reader
 torch.cuda.synchronize();init=tick()-timestamp
 seen=[];meters=[];start=tick()
 def read(i):
  a.probs.clear();p,d=a.observe(int(i));torch.cuda.synchronize()
  seen.append(int(i));meters.append(d)
  return parts_for(v,q,i,p)
 e=World(v,q,v,reader=read,data=data)
 if mode in ('Uniform','TES-V2'):
  h=tuple(e.init(12,'Uniform' if mode=='Uniform' else 'TES'));b=e.scene(h)[2]
 else:
  h,_,_,b,*_=policy(e,k,j,mode,model=net)
 torch.cuda.synchronize();elapsed=tick()-start
 assert list(h)==seen
 d=pd.DataFrame(meters).sum().to_dict()
 row=dict(video=v,q=q,mode=mode,ids=seen,answer=b,init=init,query=elapsed,planning_overhead=elapsed-d['seek_s']-d['vision_wall_s'],index_reuse=elapsed+init,first_build=elapsed+init+cost['scan']+cost['setup'],peak=torch.cuda.max_memory_allocated()/2**20,**cost,**d)
 # Fine cache only opened once action sequence, answer and timings have been sealed.
 ref=policy(World(v,q,v),k,j,mode,model=net)
 row.update(path_equal=h==ref[0],answer_equal=b==ref[3],frames_equal=d['frames']==sum(lib(v)[i]['runtime']['frames'] for i in h))
 return row
if __name__=='__main__':
 if len(sys.argv)>1:
  v,q,m=sys.argv[1:];r=single(v,q,m)
  (private/f'{v}_{m}.json').write_text(json.dumps(r))
 else:
  rows=[]
  for v,q in [(vs[0],'walking'),(vs[2],'eating')]:
   for m in ['Uniform','TES-V2','rule','N5']:
    f=private/f'{v}_{m}.json'
    if not f.exists():subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,v,q,m],check=True)
    rows.append(json.loads(f.read_text()));print(v,m,rows[-1]['query'],flush=True)
    save(8,'live',rows)
