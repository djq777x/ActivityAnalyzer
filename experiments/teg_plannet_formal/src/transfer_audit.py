"""Local validation and progress reports. No predictions or raw source paths in public summaries."""
from dataset import *
def audit():
    manifest=VIDEOS/'transfer_manifest.csv'
    if manifest.exists():
        m=read(manifest)
        assert m.file.is_unique
        for r in m.itertuples():
            assert Path(r.file).name==r.file
            item=VIDEOS/r.file
            if not item.exists() or item.stat().st_size!=r.bytes:print('Transfer mismatch:',r.file)
    inputs=read(DATA/'video_manifest.csv')
    origin=read(DATA/'annotation_manifest.csv')
    x=inputs.merge(origin[['video_id','status','Walking','uncertain']],on='video_id',validate='one_to_one')
    from mapped_video import mapped_pts
    rows=[];empty=[]
    for r in x.itertuples():
        p=LOCAL/r.video_id
        info=p/'mapped_validation.json'
        meta=json.loads(info.read_text()) if info.exists() else {}
        report=dict(video_id=r.video_id,annotation=r.status,walking=r.Walking,available=r.available,source='mapped' if r.mapped_export else 'original' if r.available else 'absent',
            verified_pts=meta.get('frames'),first_hash_match=meta.get('first_hash_match'),last_pts=meta.get('last_s'),max_step=meta.get('max_delta_s'))
        for mode in ['full','sparse']:
            rt=BEH/'window_runtime.csv' if r.video_id==D01 and mode=='full' else p/mode/'window_runtime.csv'
            if not rt.exists():continue
            d=read(rt)
            if r.video_id==D01 and mode=='full':d=d[d.method=='Full Scan']
            assert not d.window_id.duplicated().any()
            report[mode+'_windows']=len(d)
            for col in ['frames','detector_calls','tracker_calls','behavior_calls','detector_s','tracker_s','behavior_s','read_s']:
                report[mode+'_'+col]=d[col].sum()
            cost=BEH/'runtime_summary.csv' if r.video_id==D01 and mode=='full' else p/mode/'runtime_summary.csv'
            if cost.exists():
                z=read(cost)
                if r.video_id==D01 and mode=='full':z=z[z.method=='Full Scan']
                report[mode+'_tool_s']=z.end_to_end_s.iloc[-1]
            if meta:
                times=mapped_pts(VIDEOS/r.file_name)
                expected=np.histogram(times,np.arange(121)*5)[0]
                assert np.array_equal(d.frames.to_numpy(),expected[d.window_id.to_numpy(int)])
                assert (d.detector_calls==d.frames).all()
                if mode=='full' and len(d)==120:assert d.frames.sum()==meta['frames']
            report[mode+'_empty_windows']=int((d.behavior_calls==0).sum())
            for z in d[d.behavior_calls==0].itertuples():
                empty.append(dict(video_id=r.video_id,mode=mode,window_id=z.window_id,start_s=z.window_id*5,end_s=z.window_id*5+5,frames=z.frames,detector_calls=z.detector_calls,tracker_calls=z.tracker_calls,behavior_calls=0))
        if (p/'comparison.csv').exists():
            cmp=read(p/'comparison.csv').iloc[0]
            report.update(same=cmp.same,max_probability_delta=cmp.probability_delta)
        if (p/'decision.npz').exists() and (p/'decision.sha').exists():
            with np.load(p/'decision.npz') as z:
                assert len(z['a'])==len(z['r'])==len(z['x'])==len(z['g'])
                assert np.allclose(np.maximum(0,np.nanmax(z['g'],axis=(1,2))),z['r'][:,1],atol=1e-7)
                report.update(states=len(z['x']),candidate_actions=len(z['a'])*6)
            report['rollouts']=len(read(p/'rollout_records.csv'))
        rows.append(report)
    d=pd.DataFrame(rows)
    save(RES/'video_audit.csv',d)
    save(RES/'empty_behavior_windows.csv',empty or pd.DataFrame(columns=['video_id','mode','window_id','frames']))
    if (LOCAL/'laptop_copy_list.csv').exists():
        copy=read(LOCAL/'laptop_copy_list.csv')
        save(LOCAL/'remaining_copy_list.csv',copy[copy.video_id.isin(x[~x.available].video_id)])
    lines=['# 600 秒转移文件与开发集核验','',
       '转移摘要按导出文件核对。原始录像和导出文件并非等长，导出版本按实际帧 PTS 归窗。首帧对照传输端解码像素 SHA-256，严格解码到导出文件末帧。完整相对时间戳等同的判断来自传输端映射，工位无法独立比对未复制的长原片。',
       '历史派生表用于核对事件编号、类别和起止秒。D01 原始条目未随六条录像一并提供时，保留旧归档并单独标识。','',
       '|录像|原始标注状态|Walking|全扫窗|全扫帧|时序调用|稀疏窗|逐条一致|任务状态|','|---|---|---:|---:|---:|---:|---:|---|---:|']
    for row in rows:
        if not row['available']:continue
        lines.append('| '+' | '.join(str(row.get(k,'待核验')) for k in ['video_id','annotation','walking','full_windows','full_frames','full_behavior_calls','sparse_windows','same','states'])+' |')
    lines.extend(['','D01 全扫为原始历史数据。其余录像分别计量全扫和稀疏重跑。工具运行时间不含全流程初始化、特征提取及规划，不当作真实端到端成本。见 results/video_audit.csv。',f'缺少 {sum(~x.available)} 条原片，若传整片需 {int(x[~x.available].bytes.sum()):,} 字节。也可传保留相对时间戳的前 600 秒导出，需合并保留各批 video_mapping.csv、events.csv 和 annotation_progress.csv。'])
    lines+=['','## 时序调用检查','',f'全扫描中无时序模型输出的窗口共 {int(d.full_empty_windows.sum())} 个。没有可分类序列不能证明没有真实行为。空窗仍计入观察成本，原始预测保持为空。详细记录见 results/empty_behavior_windows.csv。','', '原始事件表和进度表的核对状态取自 data/annotation_manifest.csv。状态数包含同一视频的多种查询，不能用于扩大独立样本数。']
    (REPORT/'transfer_audit.md').write_text('\n'.join(lines),encoding='utf8')
    print(d[d.available].to_string(index=False))
if __name__=='__main__':audit()
