"""Scene statistics. Each ID is local to one five-second observation."""
from base import *
from itertools import groupby
from common import get,p,questions
def union(z):
 a=-1;b=-1;r=0
 for l,u in sorted(z):
  if l>b:r+=b-a;a=l
  b=max(u,b)
 return r+b-a
def annotate(z):
 def mark(run):
  for w in run:w.update(span=max(x['b'] for x in run)-run[0]['a'],n=len(run))
 for k,t in groupby(sorted(z,key=lambda w:(w['id'],w['a'])),key=lambda w:w['id']):
  run=[]
  for x in t:
   if run and (run[-1]['q']!=x['q'] or x['a']>run[-1]['b']+1e-8):
    mark(run);run=[]
   run.append(x)
  mark(run)
def ratio(a,b):return a/b if b else np.nan
def scores(d,mode):
 yes=d.ok.to_numpy();g=d['gt'].to_numpy();y=d.pred.to_numpy()
 assert not (y&~yes).any()
 k=yes if mode=='answered' else np.ones(len(d),bool)
 tp=int((y&g).sum());fp=int((y&~g).sum());fn=int((k&~y&g).sum());tn=int((yes&~y&~g).sum())
 unk=int((~yes&~g&k).sum());miss=int((~yes&g).sum());n=int(k.sum())
 assert tp+fp+fn+tn+unk==n
 return dict(scope=mode,total=len(d),evaluated=n,coverage=yes.mean(),unknown=len(d)-int(yes.sum()),unknown_positive=miss,unknown_neg_in_scope=unk,TP=tp,FP=fp,FN=fn,TN=tn,precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),F1=ratio(2*tp,2*tp+fp+fn),FPR=ratio(fp,fp+tn),fp_per_negative=ratio(fp,fp+tn+unk),gt_share=ratio(tp+fn,n),pred_share=ratio(tp+fp,n),abs_error=ratio(abs(fn-fp),n))
def tables(d):
 rows=[]
 for sec,z in d.groupby('unit'):
  for lv in ['all','cam','video']:
   for key,g in ([('all',z)] if lv=='all' else z.groupby(lv)):
    for mode in ['all','answered']:
     common=dict(unit=sec,level=lv,key=key)
     sub=[dict(**common,q=q,**scores(b,mode)) for q,b in g.groupby('q')]
     rows.extend(sub);f=pd.Series([x['F1'] for x in sub],dtype=float)
     rows.append(dict(**common,q='micro',macro_f1=f.mean(),defined=f.count(),**scores(g,mode)))
 out=pd.DataFrame(rows)
 for n,sel in [('overall',(out.level=='all')&(out.q=='micro')),('by_class',(out.level=='all')&(out.q!='micro')),('by_camera',out.level=='cam'),('by_video',out.level=='video')]:
  save(out[sel],'behavior_metrics_'+n)
def fp_table(d):
 rows=[]
 for (sec,q),t in d.groupby(['unit','q']):
  for cam,a in [('all',t),*t.groupby('cam')]:
   for typ,b in [('positive',a[a.pred]),('FP',a[a.pred&~a['gt']]),('TP',a[a.pred&a['gt']])]:
    rows.append(dict(unit=sec,q=q,cam=cam,kind=typ,units=len(b),one_id=(b.ids==1).sum(),one_id_rate=(b.ids==1).mean(),one_short=b.short.sum(),one_short_rate=b.short.mean(),one_piece=(b.segs==1).mean(),mean_ids=b.ids.mean(),mean_valid_ids=b.valid_ids.mean(),mean_max_c=b.c.mean(),high=(b.c>=.9).sum(),mean_in_unit_s=b.duration.mean(),mean_max_run_s=b.run.mean()))
 save(pd.DataFrame(rows),'false_positive_analysis')
 a=d[(d.unit==1)&~d['gt']&d.ok].copy()
 a['active_IDs']=pd.cut(a.valid_ids,[0,1,5,10,15,1000],labels=['1','2-5','6-10','11-15','16+'])
 save(a.groupby(['cam','q','active_IDs'],observed=True).pred.agg(['size','sum','mean']).reset_index(),'negative_exposure')
def main():
 cfg0=json.loads(Path('config.json').read_text());cc=cfg0['confidence'];ds=cfg0['duration'];short=cfg0['short_s']
 scene=gold();records=[];wlog=[];e5=[];streams=[];counter=0
 inp,_=get('inputs');bank=get('observed');ids={(x['video'],x['behavior']):k for k,x in questions().items()}
 for num,v in enumerate(vids(),1):
  code='V%02d'%num;cam=v[:3];g=scene[v];ref={}
  tt=pts(v)
  for q in names:
   key=ids[v,q];d=inp[key];b=bank[key]
   ref[q]=p.view(b,d['rule'],True)
   e5.append(dict(video=code,cam=cam,q=q,rule=str(d['rule']),kept=len(ref[q]['kept']),e5_seconds=union(ref[q]['runs']),valid_seconds=len(b)*5))
  for i in range(120):
   if not valid(v,i):continue
   z=atoms(v,i);annotate(z);counter+=len(z)
   rr=read(v,i);r=rr['runtime']
   wlog.append(dict(cam=cam,video=code,window=i,tracks=r['tracks'],updates=r['tracker_calls'],rows=r['rows'],classifications=len(z),stage='pass' if z else 'A' if not r['tracker_calls'] else 'B' if not r['rows'] else 'C' if r['rows']<6 else 'D'))
   for u,x in zip(z,rr['preds']):u['original']=x['start_s'];streams.append(dict(video=code,**u))
   for sec in cfg0['units']:
    for t in range(5*i,5*i+5,sec):
     end=t+sec;a=[w for w in z if w['a']<end and w['b']>t]
     n=len({w['id'] for w in a})
     for q in names:
      h=[w for w in a if w['q']==q];pairs=[(max(t,l),min(end,u)) for l,u in g[q] if l<end and u>t]
      keep=[(max(t,l),min(end,u)) for l,u in ref[q]['runs'] if l<end and u>t]
      dur=union([(max(t,w['a']),min(end,w['b'])) for w in h])
      records.append(dict(video=code,cam=cam,t=t,unit=sec,q=q,gt=bool(pairs),gt_s=union(pairs),ok=bool(a),valid_ids=n,pred=bool(h),ids=len({w['id'] for w in h}),local_ids=' '.join(str(k) for k in sorted({w['id'] for w in h})),segs=len(h),duration=dur,e5_s=union(keep),raw_s=union([(max(t,w['original']),min(end,w['b'])) for w in h if w['original']<end]),c=max((w['c'] for w in h),default=np.nan),run=max((w['span'] for w in h),default=0),confirm=any(w['n']>=2 for w in h),short=len(h)==1 and h[0]['n']==1 and h[0]['span']<short-1e-8,filtered=any(w['n']>=2 or w['span']>=short-1e-8 for w in h)))
 d=pd.DataFrame(records);w=pd.DataFrame(wlog)
 assert len(d)==1798*6*4 and counter==62356 and (w.stage!='pass').sum()==222
 assert (d.pred==(d.duration>0)).all() and (d.duration<=d.unit+1e-8).all()
 for name,z in [('scene_units',d),('window_diagnosis',w),('intervals',pd.DataFrame(streams))]:z.to_csv(D/(name+'.csv'),index=False,encoding='utf-8-sig')
 save(w.groupby(['cam','video','stage']).size().rename('windows').reset_index(),'output_stage')
 tables(d);fp_table(d)
 u=d[d.unit==1].copy()
 e=pd.DataFrame(e5).merge(u.groupby(['cam','video','q'])[['gt_s','duration','raw_s','e5_s']].sum().reset_index())
 assert np.allclose(e.e5_seconds,e.e5_s)
 save(e,'support_reconstruction')
 den=e[e.cam=='D16'].groupby('q').sum(numeric_only=True)
 old0=pd.read_csv(R/'summary/full_support.csv').query("cam=='D16'").set_index('q')
 for c0,c1 in [('e5_s','estimate'),('gt_s','reference')]:assert np.allclose(den[c0]/1200,old0.loc[den.index,c1])
 print(den.to_string())
 for fname,opts in [('confidence',[('confidence_'+str(c),u.c>=c) for c in cc]),('duration',[(f'min_{s}s',u.run>=s-1e-8) for s in ds]+[('consecutive',u.confirm),('remove_isolated_short',u.filtered)])]:
  rows=[]
  for method,y in [('original',u.pred),*opts]:
   xx=u.assign(pred=y)
   assert not (xx.pred&~u.pred).any()
   for cam,g in [('all',xx),*xx.groupby('cam')]:
    for q,j in [('micro',g),*g.groupby('q')]:rows.append(dict(method=method,cam=cam,q=q,**scores(j,'all')))
  save(pd.DataFrame(rows),fname+'_sensitivity')
 print('validated',len(w),counter,len(d))
if __name__=='__main__':main()
