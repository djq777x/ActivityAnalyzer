from reconstruct import *
def main():
 rows=[];chain=[]
 for v,q in itertools.product(vs,cats):
  t=gt(v,q);r=frozen(v,q)
  for m in ['Uniform','Motion','CLIP','CLIP+Uniform','TES-noSub','TES-V2','Full']:
   for k in ([120] if m=='Full' else cfg['budgets']):
    h=ids(v,q,k,m)
    for method,rule in [('E0',(0,0,0)),('E5',r)]:
     p,g=build(v,q,h,rule);key=dict(video=v,cam=v[:3],target=q,method=m,k=k,version=method)
     tp=match(p,t)[0];rows.append(dict(**key,fp=len(p)-tp,fn=len(t)-tp,empty_fp=not t and bool(p),unknown=sum(not lib(v)[i]['preds'] for i in h),**stats(p,t,g)))
     u=np.array([[max(0,min(b,y)-max(a,x))/(max(b,y)-min(a,x)) for x,y in p] for a,b in t]).reshape(len(t),len(p))
     pair={i for i,j in zip(*linear_sum_assignment(-np.where(u>=.1,len(t)+1+u,0))) if u[i,j]>=.1}
     for j,(a,b) in enumerate(t):
      w=[i for i in h if 5*i<b and 5*i+5>a];rr=[lib(v)[i]['runtime'] for i in w]
      c=any(x<b and y>a for i in w for x,y,_ in unit(v,q,i))
      chain.append(dict(**key,event_index=j,hit=bool(w),roi_rows=any(x['rows'] for x in rr),track=any(x['tracks'] for x in rr),classification=c,matched=j in pair,split=sum(u[j]>0)>1,merged=bool(np.any((u[j]>0)&((u>0).sum(0)>1))),count_ok=len(p)==len(t),location_ok=match(p,t)[1]>=.9,exist_ok=bool(p)))
 a=pd.DataFrame(rows);save(2,'queries',a);save(2,'chain',chain)
 w=a.groupby(['method','k','version'])[['mae','fn','fp','f10','f30','f50','empty_fp']].mean().reset_index();save(2,'summary',w);print(w[w.method=='TES-V2'])
 note(2,'chain 的 event_index 按同片同类并集时序编号。仅能判断相交窗口的 ROI 轨迹行、轨迹及同类预测，无法证明检出特定羊只。采样遗漏、无分类、拆分、合并与匹配失败可能共存。empty_fp 总数须除以 gt=0 查询数。')
if __name__=='__main__':main()
