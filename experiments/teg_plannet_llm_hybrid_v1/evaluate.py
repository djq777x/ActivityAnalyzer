"""Post-hoc evaluator. The rollout process never imports this module."""
from hybrid_decision_policy import *
def write(df,name):
 df.to_csv(O/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.8g')
def evaluate():
 tasks=read(F/'data/task_dataset.csv')
 rows=[];steps=[];segments=[]
 records=[json.loads(line) for line in (O/'private.jsonl').read_text(encoding='utf8').splitlines()]
 for v in audit.index:
  env=environment(v)
  gt=[(i,l,h) for i,(l,h) in enumerate(json.loads(tasks[(tasks.video_id==v)&(tasks.task=='location')&(tasks.behavior=='Walking')].answer.item()))]
  assert len(gt)==audit.loc[v].walking
  for d in records:
   if d['video']!=v:continue
   key={k:d[k] for k in ['video','task','budget','policy']}
   k=d['budget'];q=(d['task'],0,600)
   def err(b):return loss(b.s,match(b.s,gt),q,gt)
   b=env.root(k)
   for i in d['seed_windows']:b=b.child((i,'Seed'))
   initial=err(b)
   for a in d['trace']:
    r=dict(**key,**a)
    if 'pool' in a:
     pool=list(map(tuple,a['pool']))
     assert pool==br.options(b.s)[0]
     y=err(b);gain=y-np.array([err(b.child(m)) for m in pool])
     j=a['pick'];r.update(loss_before=y,best_gain=gain.max(),chosen_gain=gain[j],regret=gain.max()-gain[j],tie=int(np.ptp(gain)<1e-10))
     if a.get('R') is not None:r.update(risk_AE=abs(y-a['R']))
     if a.get('h')==1:
      val=np.array(a['G'])
      r.update(G_AE=np.abs(gain-val).mean(),spearman=pd.Series(gain).rank().corr(pd.Series(val).rank()) if np.ptp(gain)>1e-10 and np.ptp(val)>1e-10 else np.nan)
     if 'rank' in a:
      sub=a['rank'][:3];top=a['rank'][0]
      r.update(kept=sub,removed=a['rank'][3:],oracle_recall=int(max(gain[sub])>=gain.max()-1e-10),reranked=int(j!=top),rerank_gain=gain[j]-gain[top])
      if 'unfiltered' in a:r.update(A2_or_net_retained=int(a['unfiltered'] in sub),filter_gain=gain[j]-gain[a['unfiltered']])
    steps.append(r)
    if a['action']!='STOP':b=b.child((a['window'],a['action']))
   s=b.s;rt=env.rt.loc[sorted(s['seen'])]
   def total(x):return sum(a.get(x,0) for a in d['trace'])
   m=match(s,gt);pos=positive(s,q)
   if q[0]=='existence':
    for l in range(0,600,60):
     sub=('existence',l,l+60)
     truth=exists(gt,sub);pred=positive(s,sub)
     complete=set(range(l//5,l//5+12))<=s['seen']
     segments.append(dict(policy=key['policy'],budget=k,tp=truth*pred,fp=(1-truth)*pred,tn=int(complete and not truth and not pred),fn=int(complete and truth and not pred),abstain=int(not pred and not complete),positive_abstain=int(truth and not pred and not complete)))
   early=s['used']<k
   rows.append(dict(**key,used=s['used'],seed_order=str(d['seed_windows']),F10=m['F1_10'],F30=m['F1_30'],F50=m['F1_50'],AE=m['count_error'],predicted=len(s['events']),positive=pos,answered=int(pos or s['used']==120),initial_loss=initial,final_loss=err(b),improvement=initial-err(b),early=int(early),bad_stop=int(early and err(b)>C['error_limits'][q[0]]),rounds=len(d['trace']),llm_ms=total('llm_ms'),net_ms=total('net_ms'),plan_ms=total('plan_ms'),rollout_s=d['rollout_s'],answer_s=d['answer_s'],prior_s=0 if d['policy'] in ['H0','H7'] else env.low.source_seconds.iloc[0],tools=s['used'],detector_equiv=rt.detector_calls.sum(),behavior_equiv=rt.behavior_calls.sum()))
 ss=pd.DataFrame(segments).groupby(['policy','budget']).sum().reset_index()
 answered=ss.tp+ss.fp+ss.tn+ss.fn
 ss['coverage']=answered/(answered+ss.abstain)
 ss['accuracy']=(ss.tp+ss.tn)/answered
 ss['sensitivity']=ss.tp/(ss.tp+ss.fn)
 ss['specificity']=ss.tn/(ss.tn+ss.fp)
 ss['F1']=2*ss.tp/(2*ss.tp+ss.fp+ss.fn)
 ss['hit_all_positive']=ss.tp/(ss.tp+ss.fn+ss.positive_abstain)
 write(ss,'existence_60s')
 t=pd.DataFrame(steps);a=pd.DataFrame(rows)
 assert not a.duplicated(['video','task','budget','policy']).any()
 assert (a[a.policy!='H6stop'].used==a[a.policy!='H6stop'].budget).all()
 assert a[~a.policy.isin(['H0','H1','H7'])].groupby(['video','task','budget']).seed_order.nunique().max()==1
 write(a,'per_video_results');write(t,'decision_trace')
 u=t[t['rank'].notna()].copy()
 u['first']=u['rank'].map(lambda r:r[0])
 u['invalid']=u.errors.map(bool).astype(int)
 u['repeated']=0
 write(u,'llm_candidate_trace')
 ag=[]
 for (p,k),g in a.groupby(['policy','budget']):
  loc=g[g.task=='location'];count=g[g.task=='count'];ex=g[g.task=='existence']
  if min(len(loc),len(count),len(ex))==0:continue
  e=ex[ex.answered==1];tp=e.positive.sum();fn=len(e)-tp
  ag.append(dict(policy=p,budget=k,videos=len(loc),F10=loc.F10.mean(),sd10=loc.F10.std(),F30=loc.F30.mean(),F50=loc.F50.mean(),MAE=count.AE.mean(),RMSE=np.sqrt((count.AE**2).mean()),coverage=ex.answered.mean(),abstain=len(ex)-len(e),accuracy=e.positive.mean(),sensitivity=e.positive.mean(),specificity=np.nan,F1=2*tp/(2*tp+fn) if len(e) else np.nan,all_positive_hit=tp/len(ex),used=g.used.mean(),plan_ms=g.plan_ms.mean(),llm_ms=g.llm_ms.mean(),net_ms=g.net_ms.mean()))
 cmp=pd.DataFrame(ag);write(cmp,'policy_comparison');write(cmp[~cmp.policy.isin(['H0','H1','H2','H3','H7'])],'ablation_results')
 group=['policy','budget','task']
 cols=['used','tools','detector_equiv','behavior_equiv','rounds','prior_s','rollout_s','net_ms','llm_ms','answer_s','plan_ms']
 rt=a.groupby(group)[cols].mean().reset_index()
 rt['llm_ms_per_round']=rt.llm_ms/rt.rounds.replace(0,np.nan)
 write(rt,'runtime_results')
 stop=a[a.policy=='H6stop'].merge(a[a.policy=='H6'][['video','budget','task','final_loss']],on=['video','budget','task'],suffixes=('','_fixed'))
 stop['worse']=stop.final_loss>stop.final_loss_fixed
 write(stop.groupby(['budget','task'])[['used','early','bad_stop','worse']].mean().reset_index(),'stop_analysis')
 met=a.groupby(group)[['improvement','final_loss','used']].mean()
 tele=t.groupby(group)[['risk_AE','G_AE','spearman','regret','tie','chosen_gain']].mean()
 risk=t.dropna(subset=['R']).groupby(group)[['R','loss_before']].corr().loc[(slice(None),slice(None),slice(None),'R'),'loss_before'].droplevel(-1).rename('risk_r')
 filt=u.groupby(group)[['oracle_recall','reranked','rerank_gain','A2_or_net_retained','filter_gain','invalid','repeated','fallback']].mean()
 write(met.join(tele).join(risk).join(filt).reset_index(),'task_metrics')
 print(len(a),len(t),len(u),flush=True)
if __name__=='__main__':evaluate()

