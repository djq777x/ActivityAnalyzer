from core import *
# Evidence records are (start,end,confidence). No positive support is generated in a gap.
def rebuild(parts,h,rule):
 seam,gap,hyst=rule;h=set(h);out=[];links=[]
 for l,r,c in sorted(parts,key=lambda z:(z[0],-z[2])):
  i=int(l//5)
  if seam and i-1 in h and abs(l-5*i)<1e-7:l=i*5
  join=bool(out and l-out[-1][1]<=gap+1e-7 and all(x in h for x in range(int(out[-1][1]//5),i)))
  if hyst and c<(.45 if join else .70):continue
  if join:
   if l>out[-1][1]+1e-7:links.append((out[-1][1],l))
   out[-1]=(out[-1][0],max(out[-1][1],r))
  else:out.append((l,r))
 return tuple(out),links
def parts_for(v,q,i,pr):
 a=evidence(pr,q);first=pts(V/(v+'.mp4'))[np.searchsorted(pts(V/(v+'.mp4')),5*i)]
 return tuple((5*i if abs(l-first)<1e-6 else l,r,c) for l,r,c in a)
@functools.lru_cache(None)
def unit(v,q,i):
 return parts_for(v,q,i,lib(v)[i]['preds'])
def build(v,q,h,rule):
 if rule==(0,0,0):return source(v,q).view(h)[0],[]
 return rebuild([z for i in h for z in unit(v,q,i)],h,rule)
def stats(p,t,links):
 a=sum(y-x for x,y in p)-sum(y-x for x,y in links);b=sum(y-x for x,y in t)
 def overlap(x,y):
  return np.maximum(0,np.minimum(x[:,1,None],y[:,1])-np.maximum(x[:,0,None],y[:,0]))
 x,y=[np.array(z,float).reshape(-1,2) for z in [p,t]];o=overlap(x,y)
 occ=o.sum()-overlap(np.array(links).reshape(-1,2),y).sum()
 u=o/(np.diff(x,axis=1)+np.diff(y).T-o)
 i,j=linear_sum_assignment(-np.where(u>=.1,len(t)+1+u,0));ok=u[i,j]>=.1;i=i[ok];j=j[ok]
 short=np.diff(y).ravel()<=5
 return dict(gt=len(t),pred=len(p),mae=abs(len(t)-len(p)),duration=a,abs_seconds=abs(a-b),P=occ/a if a else np.nan,R=occ/b if b else np.nan,F=2*occ/(a+b) if a+b else 1,
 boundary=np.abs(x[i]-y[j]).mean() if len(i) else np.nan,fragments=sum((o>0).sum(0)>1),overmerge=sum((o>0).sum(1)>1),short=sum(short),short_hit=sum(short[j]),holes=len(links),gap_seconds=sum(y-x for x,y in links),**{'f'+str(z):match(p,t,z/100)[1] for z in [10,30,50]})
def rules():
 return {'E0':(0,0,0),'E1':(1,0,0),'E3':(1,0,1),**{f'E2_{s}':(1,s,0) for s in cfg['gap']},**{f'combo_{s}':(1,s,1) for s in cfg['gap']}}
def frozen(v,q):
 return tuple(json.loads((folder(1)/'selected.json').read_text())[v[:3]][q]['rule'])
def main():
 rows=[];timelines=[];settings=rules()
 for v,q in itertools.product(vs,cats):
  h=ids(v,q,120,'Full');t=gt(v,q)
  for m,r in settings.items():
   p,g=build(v,q,h,r)
   rows.append(dict(video=v,cam=v[:3],target=q,method=m,**stats(p,t,g)))
 d=pd.DataFrame(rows);choices={}
 def best(x,opts):
  a=x[x.method.isin(opts)].groupby('method').mean(numeric_only=True)
  return (a.f30-.01*a.mae).idxmax()
 for cam in cams:
  z=d[d.cam==folds.loc[cam].val];choices[cam]={}
  common=best(z,[m for m in settings if m.startswith('E2')]+['E1'])
  for q in cats:
   a=z[z.target==q];opt=best(a,list(settings)[1:]);r=settings[opt];solo=best(a,[m for m in settings if m.startswith('E2')]+['E1'])
   choices[cam][q]=dict(val=folds.loc[cam].val,rule=r,choice=opt)
   for v in [v for v in vs if v[:3]==cam]:
    h=ids(v,q,120,'Full');t=gt(v,q)
    for m,rule in {'E2':settings[common],'E4':settings[solo],'E5':r,'minus_gap':(1,0,r[2]),'minus_hysteresis':(1,r[1],0),'minus_class':settings[common]}.items():
     p,g=build(v,q,h,rule)
     rows.append(dict(video=v,cam=cam,target=q,method=m,**stats(p,t,g)))
    for m,rule in [('E0',(0,0,0)),('E1',(1,0,0)),('E3',(1,0,1)),('E5',r)]:
     p,g=build(v,q,h,rule)
     timelines.append(dict(video=v,target=q,method=m,intervals=p,nonpositive_holes=g))
 save(1,'selected.json',json.dumps(choices,indent=2));save(1,'timeline',timelines)
 a=pd.DataFrame(rows);save(1,'metrics',a)
 w=a.groupby('method').mean(numeric_only=True);s=a.groupby('method').sum(numeric_only=True)
 w['fragment_rate']=s.fragments/s['gt'];w['merge_rate']=s.overmerge/s.pred;w['short_recall']=s.short_hit/s.short
 save(1,'summary',w.reset_index());print(w.loc[['E0','E1','E2','E3','E4','E5'],['mae','f30','F']])
 note(1,'验证机位最大化平均 F1@.3 减 0.01 倍计数 MAE。短事件不超过 5 秒。碎片率按与多预测重叠的真值占比，误合并为与多真值相交的预测占比，均为时间代理。边界误差对 tIoU≥.1 一对一配对起止点取绝对均值。空空 F1=1，未定义 P/R 留空。短缺口只建立事件包络，实际占用扣除缺口，不跨未选窗。原始 E0 与接缝版分列。')
if __name__=='__main__':main()
