"""Adapter around the checksum-pinned historical runner; new caches only."""
from pathlib import Path
import hashlib,sys,os,json
import pandas as pd
E=Path('experiments').resolve()
D=E/'tes_sampler_behavior_integration'
V0=E/'teg_plannet_feasibility_v0'
def infer(video,out,mode='Sparse'):
    source=(D/'run_behavior_frozen.py').read_text(encoding='utf8')
    assert hashlib.sha256(source.encode()).hexdigest()=='c4eb199b6a37d32fe0251fb41ccccef8f83cc696328991380905c5abe6196ea1'
    out.mkdir(parents=True,exist_ok=True)
    if mode=='Sparse':
        d=pd.read_csv(V0/'selected_windows.csv')
        ids=set(d[(d.method=='P5')&(d.budget==.1)].window_id)
        assert len(ids)==12
    else:ids=set(range(120))
    # Preserve model code, weights, per-window reset, timestamps and decoder.
    lib=source[:source.index('here =')]+source[source.index('def module'):source.index('times, byte_end = read_pts()')]
    lib=lib.replace('len(values)==14983','len(values)>0 and values[-1]>599.8 and np.diff(values).max()<0.2')
    body=source[source.index('audit=json.loads'):source.index('names={"Full Scan"')]+source[source.index('with tempfile.TemporaryDirectory()'):]
    from types import SimpleNamespace
    base=Path(os.environ['TEG_MODEL_ROOT']).resolve()
    sys.path.insert(0,str(base))
    ns=dict(here=out,base=base,video=video,old=E/'tes_sampler_integration',args=SimpleNamespace(ffmpeg=os.environ['TEG_FFMPEG']),
        choices={mode:ids},names={mode:mode.lower()},selection_s={mode:0},cfg=json.loads((D/'inference_protocol.json').read_text()))
    exec(lib,ns)
    from mapped_video import mapped_pts
    times=mapped_pts(video)
    if times is None:
        times,end=ns['read_pts']()
    else:
        end=video.stat().st_size
        body=body.replace('"mpeg","-i",bounded','"mov","-i",str(video)')
        assert '"mov","-i",str(video)' in body
    ns.update(times=times,byte_end=end)
    if (out/'window_runtime.csv').exists():
        done=pd.read_csv(out/'window_runtime.csv')
        assert not done.window_id.duplicated().any()
        path=out/(mode.lower()+'_predictions.csv')
        if path.exists():
            rows=pd.read_csv(path)
            rows[rows.window_id.isin(done.window_id)].to_csv(path,index=False)
        if set(done.window_id)==ids:return
    exec(body,ns)
    result=out/(mode.lower()+'_predictions.csv')
    if not result.exists():pd.DataFrame(columns=['window_id','track_uid','start_s','end_s','pred','walking_probability']).to_csv(result,index=False)
if __name__=='__main__':
    infer(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])

def pts(video):
    source=(D/'run_behavior_frozen.py').read_text(encoding='utf8')
    assert hashlib.sha256(source.encode()).hexdigest()=='c4eb199b6a37d32fe0251fb41ccccef8f83cc696328991380905c5abe6196ea1'
    import numpy as np
    ns=dict(video=video,np=np)
    exec(source[source.index('def read_pts'):source.index('times, byte_end =')].replace('len(values)==14983','len(values)>0 and values[-1]>599.8 and np.diff(values).max()<.2'),ns)
    return ns['read_pts']()
