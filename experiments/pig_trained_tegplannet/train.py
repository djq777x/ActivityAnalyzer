import os
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import torch
from prepare import *
import sys,torch,shutil
os.environ['YOLO_CONFIG_DIR']=str(local)
os.environ['YOLO_OFFLINE']='true'
os.environ['OMP_NUM_THREADS']='1'
from ultralytics import YOLO,__version__
if __name__=='__main__':
    os.chdir(local)
    smoke=sys.argv[1]=='smoke'
    assert sha(Path('yolov8n.pt'))=='f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'
    net=YOLO('yolov8n.pt')
    assert len(net.names)==80 and net.names[0]=='person' and net.names[79]=='toothbrush'
    name='check' if smoke else 'formal'
    assert not Path(name).exists()
    from ultralytics.engine import trainer
    def check_amp_v8(model):
        im=torch.rand(2,3,640,640,device='cuda')
        probe=YOLO('yolov8n.pt').model.cuda().eval()
        with torch.inference_mode():
            a=probe(im)[0]
            with torch.autocast('cuda'):
                b=probe(im)[0]
        assert torch.isfinite(b).all() and (a-b.float()).abs().mean()<1
        return True
    trainer.check_amp=check_amp_v8
    t=time.time()
    cfg=json.loads((out/'protocol.json').read_text())
    net.train(data=str(local/'pig.yaml'),project=str(local),name=name,epochs=1 if smoke else 50,fraction=.04 if smoke else 1.,workers=0,plots=not smoke,**cfg['train'])
    d=Path(net.trainer.save_dir)
    assert net.trainer.amp
    shutil.copyfile(d/'results.csv',out/(name+'.csv'))
    (out/(name+'.json')).write_text(json.dumps(dict(seconds=time.time()-t,torch=torch.__version__,ultralytics=__version__,gpu=torch.cuda.get_device_name(),peak_MB=torch.cuda.max_memory_allocated()/1e6,best_sha=sha(d/'weights/best.pt')),indent=2))
