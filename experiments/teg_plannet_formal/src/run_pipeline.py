from feature_encoder import *
import traceback
def prepare(v,job):
    p,split,gt,queries=job
    folder=LOCAL/v;folder.mkdir(exist_ok=True)
    old=folder/'input.json'
    fp=dict(bytes=p.stat().st_size,mtime=p.stat().st_mtime_ns)
    if old.exists() and json.loads(old.read_text())!=fp:raise RuntimeError('Source changed; use fresh cache directory')
    old.write_text(json.dumps(fp))
    if (folder/'cache_manifest.json').exists():
        for rel,digest in json.loads((folder/'cache_manifest.json').read_text()).items():
            if not (folder/rel).is_file() or sha(folder/rel)!=digest:raise ValueError('Invalid cached artifact '+rel)
    cap=cv2.VideoCapture(str(p))
    shape=[int(cap.get(i)) for i in [3,4,5]];cap.release()
    from mapped_video import mapping,validate
    if mapping(p) is not None:validate(p,folder)
    elif shape!=[2560,1440,25]:raise ValueError('Unsupported historical tool input '+str(shape))
    low=evidence(p,folder/'evidence.csv')
    if v==D01:
        config=json.loads((BEH/'experiment_config.json').read_text())
        assert fp['bytes']==config['file_inventory'][p.name]['bytes']
        pred=BEH/'full_scan_predictions.csv'
        rt=read(BEH/'window_runtime.csv');rt=rt[rt.method=='Full Scan']
    else:
        invoke(p,folder/'full','Full')
        pred=folder/'full/full_predictions.csv';rt=read(folder/'full/window_runtime.csv')
    env=Environment(v,low,pred,rt)
    invoke(p,folder/'sparse','Sparse')
    sp=folder/'sparse';x=read(sp/'sparse_predictions.csv');tm=read(sp/'window_runtime.csv')
    ids=tm.window_id.tolist()
    assert len(set(ids))==len(ids)==12
    y=read(pred);y=y[y.window_id.isin(ids)].reset_index(drop=True)
    same=len(y)==len(x) and x[['window_id','track_uid','start_s','end_s','pred']].equals(y[['window_id','track_uid','start_s','end_s','pred']])
    delta=abs(x.walking_probability-y.walking_probability).max() if same and len(x) else (0 if same else None)
    save(folder/'comparison.csv',[dict(video_id=v,windows=len(ids),rows=len(x),full_rows=len(y),same=same,probability_delta=delta,
        **tm.sum(numeric_only=True).drop('window_id').to_dict(),expert_wall_s=read(sp/'runtime_summary.csv').end_to_end_s.iloc[-1] if (sp/'runtime_summary.csv').exists() else None)])
    if not same or delta>1e-5:raise RuntimeError('Sparse predictions differ; formal use blocked')
    if v==D01:
        oldsets=read(E/'tes_sampler_b5_final_ablation/selected_windows.csv')
        for k in C['limits']:
            for m,label in zip(['P0','P1','P2','P3'],['Uniform','CLIP+Uniform','w/o-Submodular','B5-Full']):
                sub=oldsets[(oldsets.video_id==v)&(oldsets['query']=='walking')&(oldsets.budget==k/120)&(oldsets.method==label)]
                assert env.select(m,k)==sub.sort_values('rank').window_id.tolist(),(m,k)
        check=match(env.seed('P3',48,48).s,gt)
        assert (check['TP'],check['FP'],check['FN'])==(11,36,2)
    stamp=hashlib.sha256(json.dumps([gt,queries,sha(pred),sha(folder/'evidence.csv'),{k:C[k] for k in ['limits','count_scale','tiou','merge_s','depth']},sha(H/'src/feature_encoder.py'),sha(H/'src/formal_env.py')]).encode()).hexdigest()
    done=folder/'decision.sha'
    if not done.exists() or done.read_text()!=stamp or not (folder/'decision.npz').exists():
        build(env,gt,queries,folder);done.write_text(stamp)
    core=[folder/'evidence.csv',folder/'sparse/window_runtime.csv',folder/'sparse/sparse_predictions.csv']
    if v!=D01:core.extend([pred,folder/'full/window_runtime.csv'])
    (folder/'cache_manifest.json').write_text(json.dumps({f.relative_to(folder).as_posix():sha(f) for f in core}))
    return env
def invoke(p,d,mode):
    rt=d/'window_runtime.csv'
    if rt.exists() and len(read(rt))==(12 if mode=='Sparse' else 120):return
    subprocess.run([sys.executable,'-B',str(H/'src/expert.py'),str(p),str(d),mode],check=True)
def main():
    if not os.environ.get('TEG_MODEL_ROOT') and (Path('E:/djq/github/RTDETR-20260623/RTDETR-main')).exists():
        os.environ['TEG_MODEL_ROOT']='E:/djq/github/RTDETR-20260623/RTDETR-main'
    if not os.environ.get('TEG_FFMPEG'):
        import shutil
        exe=shutil.which('ffmpeg') or next(Path('E:/djq/download').glob('ffmpeg*/**/bin/ffmpeg.exe'),None)
        if exe:os.environ['TEG_FFMPEG']=str(exe)
    jobs,verified=inventory()
    if os.environ.get('TEG_CLIP_SITE'):sys.path.insert(0,os.environ['TEG_CLIP_SITE'])
    status=[];envs={}
    for v,job in jobs.items():
        try:
            envs[v]=prepare(v,job)
            status.append(dict(video_id=v,stage='cache+branches',status='ok'))
        except Exception as exc:
            traceback.print_exc()
            status.append(dict(video_id=v,stage='cache+branches',status='failed',reason=str(exc)))
        save(LOCAL/'status.csv',status)
    save(RES/'stage_status.csv',[dict(video_id=r.video_id,split=r.split,ready=r.video_id in envs,stage='branch_ready' if r.video_id in envs else 'video_missing_or_size_mismatch' if not r.available else 'annotation_or_cache_blocked') for r in read(DATA/'video_manifest.csv').itertuples()])
    if envs:
        save(RES/'sparse_verification.csv',pd.concat([read(LOCAL/v/'comparison.csv') for v in envs]))
        for n in ['state_features','action_features','residual_error_labels','action_value_labels','rollout_records']:
            save(DATA/(n+'.csv'),pd.concat([read(LOCAL/v/(n+'.csv')) for v in envs]))
    if envs:
        save(DATA/'state_sources.csv',pd.concat([read(LOCAL/v/'sources.csv') for v in envs]))
    print(len(envs),'ready of 20, originals verified:',verified,flush=True)
    from transfer_audit import audit
    audit()
    if (H/'src/ablation.py').exists():
        from ablation import execute
        execute(jobs,envs,verified)
if __name__=='__main__':main()
