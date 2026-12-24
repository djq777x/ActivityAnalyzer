import os
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL',OMP_NUM_THREADS='1',YOLO_OFFLINE='true',YOLO_CONFIG_DIR=str(__import__('pathlib').Path('local').resolve()))
from perception import *
from prepare import out,local,root,targets
from evaluate import evaluate,csv_rows,write
import pandas as pd
def init():
    path=local/'formal/weights/best.pt'
    assert sha(path)==json.loads((out/'formal.json').read_text())['best_sha']
    net=YOLO(str(path))
    assert list(net.names.values())[:4]==targets
    tracker=ROOT/'cfg/trackers/bytetrack.yaml'
    args=SimpleNamespace(**yaml.safe_load(tracker.read_text(encoding='utf-8')))
    return net,args,dict(names=net.names,weight_sha=sha(path),tracker_sha=sha(tracker),source_sha=sha(Path(__file__)),device=torch.cuda.get_device_name())
def run(split):
    net,args,meta=init()
    dest=local/split
    dest.mkdir(exist_ok=True)
    (dest/'model_run.json').write_text(json.dumps(meta))
    for row in csv_rows(out/'split.csv'):
        if row['split']!=split:continue
        p=root/row['date_folder']/row['clip']
        assert sha(p/'output.json')==row['json_sha256'] and sha(p/'times.txt')==row['times_sha256']
        d=infer_clip(net,p,row,dest,0,args,json.loads(json.dumps(meta)))
        print(d['video_id'],d['frames'],flush=True)
    evaluate(SimpleNamespace(output=out/split,predictions=dest,annotated=root))
    df=pd.read_csv(out/split/'event_detection_metrics.csv')
    a=df[df.tiou==.3].groupby('behavior')[['tp','fp','fn']].sum()
    v=float((2*a.tp/(2*a.tp+a.fp+a.fn)).mean())
    f=pd.read_csv(out/split/'behavior_detection_metrics.csv').Macro_F1[0]
    print(split,f,v)
    write(out/split/'gate.csv',[dict(split=split,macro_f1=f,macro_event_f1_03=v,passed=bool(f>=.60 and v>=.50))])
if __name__=='__main__':
    import sys
    run(sys.argv[1])
