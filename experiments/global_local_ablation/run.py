"""Run deterministic cached ablations with atomic per-video checkpoints."""
import argparse
from collections import deque
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"experiment_config.json").read_text(encoding="utf-8-sig"))
IDX = np.arange(120)
KERNEL = np.maximum(0, 1-abs(IDX[:,None]-IDX)*CFG["seconds"]/CFG["radius_s"])
KEY = ["video_id","query","group","budget"]
TABLES = ["window_scores","selected_windows","intervals","query_metrics","runtime_metrics","event_coverage"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def facility(s, used, allowed):
    best = KERNEL[:,used].max(1) if used.any() else np.zeros(120)
    marginal = (np.maximum(KERNEL-best[:,None],0)*s[:,None]).sum(0)
    return int(np.argmax(np.where(allowed & ~used,marginal,-np.inf)))


def select(s,k,cos,tau):
    start = perf_counter()
    pool = np.argsort(-s,kind="stable")[:CFG["candidate_multiplier"]*k]
    used = np.zeros(120,bool)
    allowed = np.isin(IDX,pool)
    picks = []
    for _ in range(int(k*CFG["backbone_fraction"])):
        i = facility(s,used,allowed)
        used[i] = True
        picks.append((i,"backbone"))
    mid = perf_counter()
    queue = deque(sorted((i for i,_ in picks),key=lambda i:(-s[i],i)))
    while queue and len(picks)<k:
        i = queue.popleft()
        for j in (i-1,i+1):
            if 0<=j<120 and not used[j] and cos[min(i,j)]>=tau:
                picks.append((j,"extension"))
                used[j] = True
                queue.append(j)
                if len(picks)==k:
                    break
    while len(picks)<k:
        i = facility(s,used,~used)
        used[i] = True
        picks.append((i,"facility_fill"))
    return picks,mid-start,perf_counter()-mid


def video_tables(vid,w,z,tasks,events,motion_time,clip_time):
    w = w.sort_values("window_id")
    assert len(w)==120 and np.array_equal(w.window_id,IDX) and np.array_equal(w.start,IDX*5)
    assert np.array_equal(w.end,IDX*5+5) and w.valid.eq(True).all()
    z = z.astype(float).mean(axis=1)
    z /= np.linalg.norm(z,axis=1,keepdims=True)
    cos = (z[1:]*z[:-1]).sum(1)
    assert np.isfinite(cos).all()
    tau = np.median(cos)
    stats = {t:[] for t in TABLES}
    for q in tasks:
        s = w[["video_id","window_id","start","end",q,"global_score","local_topk"]].copy()
        s.columns = ["video_id","window_id","start","end","clip","global","local"]
        scores = s[["clip","global","local"]]
        assert np.isfinite(scores).all().all()
        ranks = (scores.rank(method="average")-1)/(len(scores)-1)
        s = s.join(ranks.add_suffix("_rank")).assign(query=q)
        for group,cols in CFG["groups"].items():
            s[group] = ranks[cols].mean(axis=1)
        stats["window_scores"].extend(s.to_dict("records"))
        ev = events[(events.video_id==vid)&(events.event_class==q)]
        left,right = [np.rint(ev[c].to_numpy()*1000).astype(int) for c in ["start_time","end_time"]]
        duration = right-left
        assert (duration>0).all() and (left>=0).all() and (right<=600000).all()
        overlap = np.maximum(0,np.minimum(right[:,None],(IDX+1)*5000)-np.maximum(left[:,None],IDX*5000))
        for group in CFG["groups"]:
            for budget in CFG["budgets"]:
                k = round(120*budget)
                key = dict(zip(KEY,[vid,q,group,budget]))
                picks,bt,et = select(s[group].to_numpy(),k,cos,tau)
                ids = np.sort([i for i,_ in picks])
                assert len(np.unique(ids))==len(ids)==k
                for rank,(i,stage) in enumerate(picks,1):
                    stats["selected_windows"].append(dict(**key,rank=rank,stage=stage,window_id=i,start=i*5,end=(i+1)*5))
                runs = np.split(ids,np.where(np.diff(ids)>1)[0]+1)
                covered = np.zeros(len(ev),int)
                for run in runs:
                    a,b = run[0]*5,(run[-1]+1)*5
                    stats["intervals"].append(dict(**key,start=a,end=b))
                    covered += np.maximum(0,np.minimum(right,b*1000)-np.maximum(left,a*1000))
                assert np.array_equal(covered,overlap[:,ids].sum(1))
                frac = covered/duration
                for eid,m,dur in zip(ev.event_id,covered,duration):
                    stats["event_coverage"].append(dict(**key,event_id=eid,covered_ms=m,duration_ms=dur))
                stats["query_metrics"].append(dict(**key,events=len(ev),hit=(covered>0).sum(),hit50=(2*covered>=duration).sum(),
                    sum_coverage=frac.sum(),windows=k,candidates=120,segments=len(runs)))
                stats["runtime_metrics"].append(dict(**key,stage="decision",backbone_s=bt,extension_including_fill_s=et,
                    actual_ratio=k/120,cosine_threshold=tau,fill_windows=sum(st=="facility_fill" for _,st in picks)))
    for stage,sec in [("clip_image_encoder",clip_time["image_inference"]),("clip_extraction_wall",clip_time["wall_s"]),
                      ("global_difference",motion_time["global_difference"]),("local_grid",motion_time["local_grid"])]:
        stats["runtime_metrics"].append(dict(video_id=vid,stage=stage,historical_seconds=sec,new_extraction_seconds=0))
    return {name:pd.DataFrame(rows) for name,rows in stats.items()}


def summarize(q,keys):
    counts = ["events","hit","hit50","sum_coverage","windows","candidates","segments"]
    g = q.groupby(keys,as_index=False)[counts].sum()
    n = g.events.replace(0,np.nan)
    return g.assign(recall=g.hit/n,mean_event_coverage=g.sum_coverage/n,
                    mean_segment_s=5*g.windows/g.segments,actual_ratio=g.windows/g.candidates)


def plots(out,summary,cl,vid):
    figdir = out/"figures"
    figdir.mkdir(exist_ok=True)
    for source,x,y,name,kind in [(summary,"budget","recall","budget_recall","line"),
            (summary,"budget","mean_event_coverage","budget_coverage","line"),
            (cl.query("budget==0.2 and events>0"),"query","recall","class_recall_20pct","bar"),
            (vid.query("budget==0.2"),"video_id","mean_event_coverage","video_coverage_20pct","bar")]:
        tab = source.pivot(index=x,columns="group",values=y)
        ax = tab.plot(kind=kind,figsize=(8,4),rot=20 if kind=="bar" else 0)
        ax.set_ylabel(y)
        ax.figure.tight_layout()
        ax.figure.savefig(figdir/(name+".png"),dpi=140)
        plt.close(ax.figure)


def main(a):
    out = a.out
    out.mkdir(exist_ok=True,parents=True)
    a.checkpoints.mkdir(exist_ok=True,parents=True)
    free = shutil.disk_usage(out).free
    assert free>10*2**30
    files = dict(motion=a.results/"september_window_scores.csv",motion_log=a.results/"experiment_log.json",
            manifest=a.results/"september_pilot_selection.csv",clip=a.v0/"clip_window_scores.csv",
            prompts=a.v0/"clip_prompts.json",clip_log=a.v0/"clip_extraction_log.json",cache=a.cache,
            events=a.annotations/"events.csv",progress=a.annotations/"annotation_progress.csv",
            code=Path(__file__),config=HERE/"experiment_config.json")
    hashes = {k:sha(v) for k,v in files.items()}
    sig = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    tasks = list(json.loads(files["prompts"].read_text(encoding="utf-8-sig")))
    prog = pd.read_csv(files["progress"]).query("review_status=='已完成'")
    ids = sorted(prog.video_id)
    assert len(set(ids))==len(ids)==7 and set(ids)<=set(pd.read_csv(files["manifest"]).video_id)
    assert all(json.loads(r.reviewed_intervals)==[[0,600]] and not json.loads(r.unassessable_intervals) for r in prog.itertuples())
    events = pd.read_csv(files["events"])
    events = events[events.video_id.isin(ids)]
    assert events.event_id.is_unique and events.event_class.isin(tasks+["uncertain"]).all()
    motion = pd.read_csv(files["motion"],usecols=["video_id","start","end","window_id","global_score","local_topk","valid"])
    clip = pd.read_csv(files["clip"])
    w = motion.merge(clip,on=["video_id","window_id","start","end"],validate="one_to_one")
    assert len(w)==840 and set(w.video_id)==set(ids)
    mlog = {r["video_id"]:r["runtime"] for r in json.loads(files["motion_log"].read_text(encoding="utf-8-sig"))["runs"]}
    clog = json.loads(files["clip_log"].read_text(encoding="utf-8-sig"))["videos"]
    chunks = {t:[] for t in TABLES}
    with np.load(a.cache) as cache:
        cacheids = cache["video_ids"].tolist()
        visual = cache["features"]
        assert set(cacheids)==set(ids) and visual.shape==(7,120,3,512)
        for vid in ids[:1] if a.smoke else ids:
            cp = a.checkpoints/(sig+"_"+vid+".zip")
            if not cp.exists():
                tables = video_tables(vid,w[w.video_id==vid],visual[cacheids.index(vid)],tasks,events,mlog[vid],clog[vid])
                tmp = cp.with_suffix(".tmp")
                with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
                    for t,df in tables.items():
                        z.writestr(t,df.to_csv(index=False))
                tmp.replace(cp)
                print("computed",vid,flush=True)
            else:
                print("resumed",vid,flush=True)
            with ZipFile(cp) as z:
                for t in TABLES:
                    chunks[t].append(pd.read_csv(BytesIO(z.read(t))))
    frames = {t:pd.concat(parts,ignore_index=True) for t,parts in chunks.items()}
    for t,df in frames.items():
        df.to_csv(out/(t+".csv"),index=False,na_rep="N/A")
    q = frames["query_metrics"]
    v = summarize(q,["video_id","group","budget"])
    c = summarize(q,["query","group","budget"])
    summary = summarize(q,["group","budget"])
    eligible = events[events.video_id.isin(q.video_id.unique()) & events.event_class.isin(tasks)]
    assert (summary.events==len(eligible)).all() and np.allclose(summary.actual_ratio,summary.budget)
    assert (c[c.events==0].recall.isna()).all()
    summary = summary.merge(c.groupby(["group","budget"],as_index=False).agg(macro_recall=("recall","mean"),macro_coverage=("mean_event_coverage","mean")))
    for name,df in [("event_metrics",v),("class_metrics",c),("summary",summary)]:
        df.to_csv(out/(name+".csv"),index=False,na_rep="N/A")
    events[events.event_class=="uncertain"][["video_id","event_id","event_class","start_time","end_time"]].to_csv(out/"uncertain.csv",index=False)
    plots(out,summary,c,v)
    (out/"run_log.json").write_text(json.dumps(dict(inputs_sha256=hashes,base=CFG["base_commit"],videos=q.video_id.unique().tolist(),
        groups=len(q),certain_events=len(eligible),free_bytes_start=free,free_bytes_end=shutil.disk_usage(out).free),indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for key in ["results","v0","cache","annotations","checkpoints","out"]:
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    main(parser.parse_args())
