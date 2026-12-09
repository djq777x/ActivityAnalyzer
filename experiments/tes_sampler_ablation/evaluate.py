import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run import ROOT,V2,CFG,sha

def aggregate(df,keys):
    cols=['n','hit','hit25','hit50','cov_sum','positive_windows','windows']
    out=df.groupby(keys,as_index=False)[cols].sum()
    for col,num in [('recall','hit'),('r25','hit25'),('r50','hit50'),('coverage','cov_sum')]:
        out[col]=out[num]/out.n.replace(0,np.nan)
    out['precision']=out.positive_windows/out.windows
    return out

def main(ann):
    tic=time.perf_counter()
    ref=json.loads((V2/'runtime.json').read_text())
    hashes={f:sha(ann/f) for f in ref['annotation_sha256']}
    assert hashes==ref['annotation_sha256']
    prog=pd.read_csv(ann/'annotation_progress.csv').query("review_status=='已完成'")
    assert len(prog)==7 and all(json.loads(r.reviewed_intervals)==[[0,600]] and not json.loads(r.unassessable_intervals) for r in prog.itertuples())
    ev=pd.read_csv(ann/'events.csv')
    ev=ev[ev.video_id.isin(prog.video_id)]
    assert ev.event_id.is_unique and len(ev)==111
    ev=ev[ev.event_class.isin(CFG['tasks'])]
    assert len(ev)==110
    sel=pd.read_csv(ROOT/'selected_windows.csv.gz')
    assert set(sel.video_id)==set(prog.video_id)
    rows=[]
    cases=[]
    for (v,q),g in sel.groupby(['video_id','query']):
        e=ev[(ev.video_id==v)&(ev.event_class==q)]
        a,b=[np.rint(e[col].to_numpy()*1000).astype(int) for col in ('start_time','end_time')]
        start=np.arange(120)*5000
        mat=np.maximum(0,np.minimum(b[:,None],start+5000)-np.maximum(a[:,None],start))
        assert np.array_equal(mat.sum(1),b-a) and (b>a).all()
        for (m,u),part in g.groupby(['method','budget']):
            ids=part.window_id.to_numpy()
            assert len(set(ids))==len(ids)==round(120*u) and (part.end-part.start).sum()==5*len(ids)
            h=mat[:,ids].sum(1)
            rows.append(dict(method=m,budget=u,video_id=v,query=q,n=len(e),hit=sum(h>0),hit25=sum(4*h>=b-a),hit50=sum(2*h>=b-a),cov_sum=sum(h/(b-a)),positive_windows=mat[:,ids].any(0).sum(),windows=len(ids)))
            if m in ('A0','A2','A5','A6'):
                cases.extend(dict(method=m,budget=u,video_id=v,query=q,event_id=r.event_id,start=r.start_time,end=r.end_time,coverage=c) for r,c in zip(e.itertuples(),h/(b-a)))
    df=pd.DataFrame(rows)
    assert len(df)==2688
    df=pd.concat([df]+[df[df.method==m].assign(method=alias) for alias,m in CFG['aliases'].items()])
    keys=['method','budget']
    cl=aggregate(df,keys+['query'])
    mi=aggregate(df,keys)
    assert (mi.n==110).all()
    mi=mi.merge(cl.groupby(keys,as_index=False).agg(**{'macro_'+c:(c,'mean') for c in ['recall','coverage','r25','r50','precision']}))
    for name,x in [('metrics',mi),('by_class',cl),('by_video',aggregate(df,keys+['video_id']))]:
        x.to_csv(ROOT/(name+'.csv'),index=False,na_rep='NA')
    dd=pd.DataFrame(cases).pivot(index=['budget','video_id','query','event_id','start','end'],columns='method',values='coverage').reset_index()
    failures=dd[(dd.A6==0)&((dd.A0>0)|(dd.A2>0)|(dd.A5>0))]
    failures.to_csv(ROOT/'failure_cases.csv',index=False)
    hits=mi.pivot(index='method',columns='budget',values='hit')
    for m,seq in dict(A0=[41,58,83,99],A2=[39,55,71,98],A6=[39,60,82,105]).items():assert hits.loc[m].tolist()==seq
    out=ROOT/'figures'
    out.mkdir(exist_ok=True)
    for name,col,methods in [('budget','recall',['A0','A2','A6']),('facility','recall',list(hits.index[:7])),('evidence','recall',[m for m in hits.index if m[0] in 'BC']),('coverage','coverage',['A0','A2','A3','A4','A5','A6'])]:
        ax=mi.pivot(index='budget',columns='method',values=col)[methods].plot(marker='.',ylabel=col)
        ax.figure.tight_layout()
        ax.figure.savefig(out/(name+'.png'),dpi=130)
        plt.close(ax.figure)
    (ROOT/'verification.json').write_text(json.dumps(dict(annotation_sha256=hashes,unique_groups=2688,events=110,archive_checks_passed=True,eval_seconds=time.perf_counter()-tic),indent=2))
    print(hits.to_string())
    print(mi.query("method in ['A0','A2','A5','A6']").pivot(index='method',columns='budget',values='coverage').round(3))
    print(cl.query("budget==0.2").pivot(index='query',columns='method',values='hit').to_string())
    print(failures.head(1).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--annotations',type=Path,required=True)
    main(p.parse_args().annotations)
