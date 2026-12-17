from audit import *
from math_sampling import norm,uniform
from rule_based_planner import Planner
import sys,platform,traceback
B=[.05,.1,.2,.4]
SEEDS=[42,123,2026]
METHODS=['E1','E2','E3','E4','E5','E6']
def choose(method,k,c,g,seed):
    n=len(g)
    if method=='E1':return np.random.default_rng(seed).choice(n,k,replace=False).tolist()
    if method=='E2':return uniform(n,k)
    if method=='E3':return np.argsort(-c,kind='stable')[:k].tolist()
    ids=uniform(n,k//2)
    s=c if method=='E4' else (c+g)/2
    if method=='E6':
        planner=Planner(dict(seconds=n*5,window_s=5,radius_s=15,explore_period=4))
    while len(ids)<k:
        if method=='E6':
            if ids:i=planner.explore(set(ids),s)[0]
            else:i=int((planner.K*s[:,None]).sum(0).argmax())
        else:
            v=s.copy();v[ids]=-np.inf;i=int(v.argmax())
        ids.append(i)
    return ids
def metrics(ids,events):
    windows=union([(5*i,5*i+5) for i in ids])
    assert length(windows)==len(ids)*5
    hits=np.array([sum(max(0,min(b,y)-max(a,x)) for x,y in windows) for a,b in events])
    f=np.array([h/(b-a) for h,(a,b) in zip(hits,events)])
    return dict(events=len(f),hit=sum(f>0),h10=sum(f>=.1),h30=sum(f>=.3),h50=sum(f>=.5),
                covered=f.sum(),valid_s=hits.sum(),negative_s=0 if events else len(ids)*5)
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)
def setup(tasks):
    import torch,clip
    from PIL import Image
    assert torch.cuda.is_available() and hasattr(clip,'tokenize')
    print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),flush=True)
    pt=next((p for p in [Path(os.getenv('TEG_CLIP','ViT-B-32.pt')),ROOT/'ViT-B-32.pt',Path.home()/'.cache/clip/ViT-B-32.pt',CACHE/'ViT-B-32.pt',ROOT/'models/ViT-B-32.pt'] if p.is_file()),None)
    if pt is None:raise FileNotFoundError('设置 TEG_CLIP 指向已有 ViT-B-32.pt')
    sha=digest(pt)
    assert sha==json.loads((HERE/'clip.json').read_text())['weight_sha256']
    start=CLOCK()
    model,prep=clip.load(str(pt),device='cuda',jit=False)
    model.eval()
    prompts=['a person '+c for c in tasks]
    key=sha[:12]+hashlib.sha256(('clip-v1-'+str(torch.__version__)+digest(Path(clip.__file__).parent/'clip.py')).encode()).hexdigest()[:12]
    tp=CACHE/(key+'-'+'-'.join(tasks)+'.npz')
    if not tp.exists():
        with torch.no_grad():text=unit(model.encode_text(clip.tokenize(prompts).cuda()).float().cpu().numpy())
        cached(tp,text=text,setup_s=CLOCK()-start)
    with np.load(tp) as z:text=z['text'];setup_s=float(z['setup_s'])
    assert np.isfinite(text).all() and np.allclose(np.linalg.norm(text,axis=1),1,atol=1e-4)
    batch=[min(32,max(1,int(torch.cuda.mem_get_info()[0]/2**30)*4))]
    print('batch',batch,flush=True)
    def features(path):
        cp=path.with_name(path.stem+key+'.npz')
        old=path.with_name(path.stem+sha[:12]+'0b06816be4ef.npz')
        if not cp.exists() and old.exists():cp=old
        if not cp.exists():
            t=CLOCK()
            with np.load(path) as z:frames=z['rgb']
            result=[]
            with torch.no_grad():
                i=0
                while i<len(frames):
                    try:
                        x=torch.stack([prep(Image.fromarray(f)) for f in frames[i:i+batch[0]]]).cuda()
                        result.append(model.encode_image(x).float().cpu().numpy())
                        i+=len(x)
                        del x
                    except torch.cuda.OutOfMemoryError:
                        if batch[0]<=1:raise
                        batch[0]//=2
                        x=None
                        torch.cuda.empty_cache()
                        print('batch reduced',batch)
            cached(cp,image=unit(np.concatenate(result)),clip_s=CLOCK()-t)
        else:print('CLIP cache hit',path.stem[:10],flush=True)
        with np.load(cp) as z:
            image=z['image'];elapsed=float(z['clip_s'])
        with np.load(path) as z:g=norm(z['G'])
        assert np.isfinite(image).all() and np.allclose(np.linalg.norm(image,axis=1),1,atol=1e-4) and len(image)==len(g)*3
        return image.reshape(len(g),3,-1),g,elapsed
    return features,text,setup_s,dict(batch=batch,prompts=prompts,sha=sha,clip_impl=key,torch=str(torch.__version__),gpu=torch.cuda.get_device_name())
def select_video(v,path,duration,tasks,features,text):
    image,g,cs=features(path)
    vectors=unit(image.mean(1));rows=[];windows=[]
    for task,query in zip(tasks,text):
        for b in B:
            k=int(duration*b//5)
            for m in METHODS:
                for seed in SEEDS if m=='E1' else [0]:
                    t=CLOCK()
                    c=norm((image@query).mean(1)) if m not in ['E1','E2'] else None
                    ids=choose(m,k,c,g,seed)
                    dt=CLOCK()-t
                    assert len(set(ids))==len(ids)==k and all(0<=i<len(g) for i in ids) and 5*k<=duration*b+1e-9
                    key=dict(video=v,task=task,budget=b,method=m,seed=seed)
                    for j,i in enumerate(ids):windows.append(dict(**key,rank=j,window=i,start=5*i,end=5*i+5))
                    sim=vectors[ids]@vectors[ids].T
                    rows.append(dict(**key,ids=ids,duration=duration,k=k,sampled_s=k*5,decision_s=dt,clip_s=cs,
                                     redundancy=sim[np.triu_indices(k,1)].mean() if k>1 else np.nan))
    return rows,windows
def evaluate(rows,ev):
    values=[]
    lookup={(r,v,c):list(zip(g.start,g.end)) for (r,v,c),g in ev.groupby(['rule','video','task'])}
    for row in rows:
        for rule in ['majority','two']:
            t=CLOCK()
            score=metrics(row['ids'],lookup.get((rule,row['video'],row['task']),[]))
            values.append(dict(**row,**score,rule=rule,eval_s=CLOCK()-t))
    return pd.DataFrame(values).drop(columns='ids')
def rates(d):
    for a,b in zip(['ER','ER10','ER30','ER50','TC'],['hit','h10','h30','h50','covered']):
        d[a]=d[b]/d.events.replace(0,np.nan)
    d['SP']=d.valid_s/d.sampled_s.replace(0,np.nan)
    d['actual']=d.sampled_s/d.duration
    return d
def summarize(d,extra):
    keys=['rule','method']+extra
    fields='events hit h10 h30 h50 covered valid_s negative_s sampled_s duration k decision_s eval_s'.split()
    by=keys+['seed','budget']
    s=d.groupby(by)[fields].sum().join(d.groupby(by).redundancy.mean()).reset_index()
    s=rates(s)
    auc=[]
    for _,g in s.groupby(keys+['seed']):
        g=g.sort_values('budget').copy()
        g['AUC']=(np.trapezoid if hasattr(np,'trapezoid') else np.trapz)(g.ER,g.actual)
        auc.append(g)
    z=pd.concat(auc).groupby(keys+['budget'])
    return z.mean(numeric_only=True).drop(columns='seed').join(z[['ER','ER10','ER30','ER50','TC','SP','redundancy','AUC']].std().add_suffix('_sd')).reset_index()
def paired(d):
    out=[]
    for b,g in d.groupby('budget'):
        h=g.groupby(['video','method'])[['events','hit','covered','redundancy']].mean().unstack()
        idx=np.random.default_rng(42).integers(len(h),size=(2000,len(h)))
        for ref in ['E2','E5']:
            for key in ['hit','covered','redundancy']:
                a=(h[key].E6-h[key][ref]).to_numpy()
                if key=='redundancy':
                    if np.isnan(a).all():continue
                    samples=np.nanmean(a[idx],axis=1);point=np.nanmean(a)
                else:
                    den=h.events.E6.to_numpy()
                    samples=a[idx].sum(1)/np.where(den[idx].sum(1)>0,den[idx].sum(1),np.nan)
                    point=a.sum()/den.sum()
                lo,hi=np.nanpercentile(samples,[2.5,97.5])
                out.append(dict(budget=b,contrast='E6-'+ref,metric={'hit':'ER','covered':'TC'}.get(key,key),delta=point,low=lo,high=hi))
    return pd.DataFrame(out)
def report(d,md,setup_s,config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rates(d)
    main=summarize(d,[])
    save('sensitivity.csv',main)
    main=main[main.rule=='majority']
    d=d[d.rule=='majority'].copy()
    save('main_results.csv',main);save('per_video_results.csv',d)
    save('per_class_results.csv',summarize(d,['task']))
    save('negative_queries.csv',d[d.events==0])
    ab=paired(d);save('ablation_results.csv',ab)
    rt=main[['method','budget','decision_s','eval_s']].copy()
    rt['decode_probe_s']=md.decode_probe_s.sum()
    rt['motion_s']=np.where(rt.method.isin(['E5','E6']),md.motion_s.sum(),0)
    rt['clip_with_setup_s']=np.where(rt.method.isin(['E1','E2']),0,setup_s+d.groupby('video').clip_s.first().sum())
    rt['full_s']=rt.decision_s+rt.decode_probe_s+rt.motion_s+rt.clip_with_setup_s
    save('runtime_results.csv',rt)
    for name,y,data in [('coverage_budget_curve','ER',main),('temporal_coverage_curve','TC',main),('submodular_ablation','ER',main[main.method.isin(['E5','E6'])]),('runtime_comparison','full_s',rt)]:
        fig,ax=plt.subplots()
        for m,g in data.groupby('method'):ax.plot(g.budget*100,g[y],'-o',label=m)
        ax.set(xlabel='Budget (%)',ylabel=y,xticks=[5,10,20,40]);ax.legend();ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(OUT/(name+'.png'),dpi=160);plt.close(fig)
    p=d[d.method.isin(['E2','E5','E6'])].pivot(index=['video','task','budget'],columns='method',values='hit')
    p['loss_vs_uniform']=p.E2-p.E6
    bad=p[p.loss_vs_uniform>0].sort_values('loss_vs_uniform',ascending=False)
    fail=f'# 失败案例\n\n相对均匀采样少命中的视频、任务及预算组合共 {len(bad)} 个。下表为命中事件数。\n\n'+bad.head(20).to_string()
    if len(bad):
        v,c,b=bad.index[0]
        x=d[(d.video==v)&(d.task==c)&(d.budget==b)&d.method.isin(['E2','E5','E6'])]
        fail+='\n\n最大损失案例的有效时间、事件覆盖与视觉相似度如下。固定半数均匀点会改变全均匀格点，15 秒核奖励高分邻域覆盖，不能保证短事件命中。表中差异只能说明关联。\n\n'+x[['method','valid_s','TC','redundancy']].to_string(index=False)
    (OUT/'failure_analysis.md').write_text(fail,encoding='utf8')
    lines=['# CLAD 采样实验','全部视频测试，无调参。每个视频和任务独立计费。按文件名排序的前五条完成预实验，也纳入全量。', (OUT/'dataset_audit.md').read_text(encoding='utf8'),
    'E1 随机，E2 均匀，E3 CLIP 排序，E4 半均匀加 CLIP，E5 半均匀加融合排序，E6 半均匀加 B5 次模贪心。复用正式 P3 的全局灰度运动和 CLIP 分别极差归一化后等权融合，半径 15 秒，人体提示替换羊只提示，无检测或行为模型。窗口及步长 5 秒，尾段不补，按总时长预算向下取整，均匀数取半向下。配置见 experiment_config.json。',
    '主表按事件微平均，ER 为正重叠，ER10/30/50 要求覆盖相应比例，TC 为平均覆盖比例，SP 为有效时间除采样时间，actual 为采样时间除总时长。无事件不计召回，负样本开销保留。AUC 为四个实际预算点间梯形积分。冗余为窗向量（三帧均值单位化）两两余弦的片任务均值，少于两窗留空。随机三次独立汇总后取均值和样本标准差。',
    main[['method','budget','actual','ER','ER_sd','ER10','ER30','ER50','TC','SP','redundancy','AUC']].to_string(index=False),
    '视频配对重采样 2000 次，95% 百分位区间。正的冗余差表示更相似。',ab.to_string(index=False),
    '完整时间为首次元数据探测与特征阶段解码、所需特征和决策之和，各预算单独估算，跨任务共享。均匀与随机也计共同解码，实际仅索引选窗可更快。含探测与图像准备，不含落盘、评价及下游识别。',rt.to_string(index=False),fail,
    '多数票可能遗漏分歧大的短动作。两票敏感性见 sensitivity.csv。场景覆盖不能推断识别准确率。']
    for r in ab[ab.metric=='ER'].itertuples():
        lines.append(f'{r.budget:.0%} {r.contrast} 召回差 {r.delta:+.2%}，'+('区间跨零或含零，方向不确定。' if r.low<=0<=r.high else '区间未含零。'))
    (OUT/'CLAD完整实验报告.md').write_text('\n\n'.join(lines),encoding='utf8')
def selection(v,path,duration,tasks,features,text,config):
    sig=hashlib.sha256(json.dumps([v,path.stem,tasks,config['sha'],config.get('clip_impl'),config['files'],B,SEEDS],sort_keys=True).encode()).hexdigest()
    f=CACHE/(sig+'.selection.json')
    if f.exists():
        obj=json.loads(f.read_text(encoding='utf8'))
        rows,windows=obj['rows'],obj['windows']
        for r in rows:
            if r['redundancy'] is None:r['redundancy']=np.nan
        print('RESUME',v)
    else:
        rows,windows=select_video(v,path,duration,tasks,features,text)
        atomic_json(f,dict(rows=[dict(r,redundancy=None) if not np.isfinite(r['redundancy']) else r for r in rows],windows=windows))
    expected={(c,b,m,s) for c in tasks for b in B for m in METHODS for s in (SEEDS if m=='E1' else [0])}
    def key(r):return tuple(r[x] for x in ['task','budget','method','seed'])
    if {key(r) for r in rows}!=expected or len(rows)!=len(expected):raise ValueError('incomplete selection '+v)
    by={}
    for w in windows:
        i=w['window']
        assert w['video']==v and w['start']==i*5 and w['end']==i*5+5
        by.setdefault(key(w),[]).append(i)
    for r in rows:
        k=int(duration*r['budget']//5)
        ids=r['ids']
        assert r['video']==v and r['sampled_s']==k*5 and r['k']==len(ids)==len(set(ids))==k
        assert ids==by.get(key(r),[]) and all(0<=i<duration//5 for i in ids)
        if r['method'] in ('E5','E6'):assert ids[:k//2]==uniform(int(duration//5),k//2)
    return rows,windows

def main():
    if not __debug__:raise SystemExit('disable -O')
    import test_cpu
    test_cpu.tests()
    cv2.setNumThreads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    pilot=OUT/'pilot';pilot.mkdir(exist_ok=True)
    def state(stage,**kwargs):atomic_json(OUT/'status.json',dict(stage=stage,**kwargs))
    state('preflight')
    md,paths,ev,tasks,raw=audit()
    order=sorted(paths)
    atomic_json(pilot/'videos.json',order[:5])
    print('PILOT',order[:5],'tasks',tasks)
    if ev is None:print('缺少已验证时间轴。仅执行前五片选窗，不评价。')
    features,text,setup_s,config=setup(tasks)
    config.update(tasks=tasks,budgets=B,seeds=SEEDS,seconds=5,stride=5,radius=15,split='all_test',pilot=order[:5],motion=CFG,source='26c2b88d3e7dc25e6628256c4e63a5885acabf56',files={p.name:digest(p) for p in HERE.glob('*.py')})
    atomic_json(OUT/'experiment_config.json',config)
    rows=[];windows=[];events=[];records=[]
    for i,v in enumerate(order,1):
        phase='pilot' if i<=5 else 'formal'
        print(phase,i,'/',len(order),v,flush=True)
        state(phase,video=v,index=i)
        path,pts=prepare(v,paths[v],md)
        if ev is not None:
            events.append(seconds(v,md,pts,ev))
            records.append(seconds(v,md,pts,raw))
        rr,ww=selection(v,path,md.loc[v,'duration'],tasks,features,text,config)
        rows.extend(rr);windows.extend(ww)
        if i==5:
            pd.DataFrame(windows).to_csv(pilot/'selected_windows.csv',index=False)
            md.loc[order[:5]].to_csv(pilot/'video_metadata.csv')
            if ev is None:
                state('blocked_timeline')
                raise SystemExit('已缓存五片选窗。缺已核实的 datasets/CLAD/verified_timeline.csv，停止评价。见 dataset_audit.md')
            p=rates(evaluate(rows,pd.concat(events)))
            assert len(p)==2*len(rows) and (p.hit<=p.events).all()
            for col in ['ER','ER10','ER30','ER50','TC','SP','actual']:
                assert p[col].dropna().between(-1e-9,1+1e-9).all()
            assert (p.actual<=p.budget+1e-9).all()
            p.to_csv(pilot/'per_video_results.csv',index=False)
            summary=summarize(p[p.rule=='majority'],[])
            assert len(summary)==24
            summary.to_csv(pilot/'main_results.csv',index=False)
            print('PILOT PASS, continuing all videos',flush=True)
    atomic_json(OUT/'experiment_config.json',config)
    state('report')
    save('video_metadata.csv',md.reset_index())
    df=pd.concat(records)
    save('annotation_records.csv',df)
    save('annotation_statistics.csv',df.groupby(['raw','task'],as_index=False).agg(rows=('a','size'),videos=('video','nunique'),frames=('span_frames_inclusive','sum'),annotator_seconds=('seconds','sum')))
    ev=pd.concat(events)
    save('normalized_events.csv',ev)
    save('selected_windows.csv',pd.DataFrame(windows))
    report(evaluate(rows,ev),md,setup_s,config)
    state('done',videos=len(paths))
    print('DONE',OUT)
if __name__=='__main__':main()

