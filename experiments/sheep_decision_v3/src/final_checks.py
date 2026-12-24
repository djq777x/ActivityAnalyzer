from compare import *
def main():
 a=pd.read_csv(folder(8)/'query_detail.csv.gz')
 rows=[];detail=[]
 for v,q in itertools.product(vs,cats):
  t=gt(v,q);d=a[(a.video==v)&(a.target==q)]
  for r in d.itertuples():
   h=ast.literal_eval(r.ids)
   unknown=sum(not lib(v)[i]['preds'] for i in h)+120-len(h)
   strict_refuse=not r.exists and unknown>0
   rows.append(dict(video=v,target=q,k=r.k,method=r.mode,adaptive=r.adaptive,task=r.task,unknown=unknown,conservative_refusal=strict_refuse,conservative_correct=not strict_refuse and r.forced,logical_calls=len(h),
    frame_calls=sum(lib(v)[i]['runtime']['frames'] for i in h),behavior_calls=sum(len(lib(v)[i]['preds']) for i in h)))
  for k in cfg['budgets']:
   h=ids(v,q,k,'TES-V2')
   for m,rule in [('E0',(0,0,0)),('E5',frozen(v,q))]:
    p,g=build(v,q,h,rule);tp=match(p,t)[0]
    detail.append(dict(video=v,target=q,k=k,method=m,gt_count=len(t),tp=tp,over=max(len(p)-len(t),0),under=max(len(t)-len(p),0),cancel=int(tp<len(p)==len(t)),count_ok=len(t)==len(p)))
 b=pd.DataFrame(rows)
 save(8,'conservative',b.groupby(['method','adaptive','task','k']).mean(numeric_only=True).reset_index())
 save(2,'count_diagnostics',pd.DataFrame(detail).groupby(['method','k']).sum(numeric_only=True).reset_index())
 # Same-cost inference checks for pairing
 raw=pd.read_csv(folder(8)/'paired_raw.csv.gz')
 assert raw.groupby(['video','target','task','seed','k']).used.nunique().max()==1
 d=pd.read_csv(folder(6)/'trajectories.csv.gz')
 assert d[d.adaptive].used.le(d[d.adaptive].k).all()
 save(6,'stop_effects',d[d.adaptive].groupby(['mode','k'])[['wrong','early','avoidable','used']].sum().reset_index())
 print(len(raw),len(b))
if __name__=='__main__':main()
