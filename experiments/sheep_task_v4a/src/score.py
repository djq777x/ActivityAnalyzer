from reference import *
def stop_at(path,j,c):
 k=len(path);start=initnum(k)
 for n in range(start,k):
  z=path[n-1]
  if j in 'AB':
   if z['ret'] and z['ret'][2]>=c:return n
  elif min(z['seconds'])>=10 and n>=4:
   w=path[n-4:n]
   if any(None in r['bins'] for r in w):continue
   if np.max(np.abs(np.diff([r['bins'] for r in w],axis=0)))>.02+eps:continue
   if j=='D' and (len({(r['peak'],r['trend']) for r in w})!=1 or z['trend']==None):continue
   return n
 return k
def calibrate(records,j):
 for c in ([.7,.8,.9,.95] if j in 'AB' else [0]):
  a=[]
  for uid,path,y in records:
   n=stop_at(path,j,c)
   if n==len(path):continue
   z=path[n-1]
   x=losses(z,y)[j];full=losses(path[-1],y)[j]
   a.append((uid,1 if x==None else x if j in 'AB' else x-full if j=='C' else int(x>full)))
  if not a:continue
  v=pd.DataFrame(a,columns=['uid','cost']).groupby('uid').cost.mean()
  if len(v)>=(5 if j in 'AB' else 1) and v.mean()<=(.02 if j=='C' else .2)+eps:return c,len(v),v.mean()
 return None,0,None
def evaluate(b):
 paths=read('paths%d'%b);inputs,_=read('inputs');ys=gold()
 rows=[];stops=[];first=[];initial=[];settings=[];step=[];answers=[]
 for cam in sorted(set(d['cam'] for d in inputs.values())):
  val=next(d['val'] for d in inputs.values() if d['cam']==cam)
  assert val!=cam
  for m in cfg['methods']:
   records=[(u,p,ys[u]) for (u,s,method),p in paths.items() if method==m and inputs[u]['cam']==val and not ys[u]['excluded']]
   for j in 'ABCD':
    c,n,x=calibrate(records,j)
    settings.append(dict(cam=cam,val=val,m=m,task=j,c=c,n=n,validation_loss=x))
 th={(r['cam'],r['m'],r['task']):r['c'] for r in settings}
 save(pd.DataFrame(settings),'calibration'+str(b))
 for (uid,s,m),path in paths.items():
  d=inputs[uid];y=ys[uid];t=y['events'];pos=bool(t);cam=d['cam']
  k=len(path);z=path[-1];assert len({r['i'] for r in path})==k==len(d['ok'])*b//100
  key=dict(uid=uid,cam=cam,q=d['q'],seed=s,m=m,b=b)
  for n,r in enumerate(path,1):
   step.append(dict(**key,n=n,remaining=k-n,**r))
  for j,pred in zip('ABCD',[z['yes'],z['ret'],z['occ'],[z['peak'],z['trend']]]):
   answers.append(dict(**key,id=uid+j,answer=pred,excluded=y['excluded'],loss=losses(z,y)[j] if not y['excluded'] else None))
  if y['excluded']:continue
  p=z['peak'];pk=y['peak'];ret=z['ret'];a=z['yes'];cover=z['occ']!=None
  err=(z['occ']-y['occ'])*100 if cover else np.nan
  v=losses(z,y);firsthit=next((n for n,r in enumerate(path,1) if hit(r['ret'],t)),None)
  rows.append(dict(**key,k=k,seconds=k*5,frames=z['frames'],calls=z['calls'],index_s=d['index'] if m in ('T','Tadd') or any(r['why']=='fallback' for r in path) else 0,classified=sum(z['seconds']),positive=pos,A=1-v['A'],answered=int(a!=None),answer_acc=int(a==pos) if a!=None else None,tp=int(a and pos or 0),fp=int(a and not pos or 0),fn=int(a==False and pos),miss=int(a!=True and pos),false_yes=int(a==True) if not pos else None,false_no=int(a==False) if pos else None,
    B=int(hit(ret,t)) if pos else None,Bneg=int(bool(ret)) if not pos else None,old=int(hit(z['old'],t)) if pos else None,lo=int(hit(ret,t,.25)) if pos else None,hi=int(hit(ret,t,.75)) if pos else None,
    first=firsthit,cap=(firsthit or k) if pos else None,ever=int(firsthit!=None) if pos else None,
    C=abs(err),bias=err,cover=cover,Closs=v['C'],D=1-v['D'],peak=int(bool(p and set(p)&set(pk))) if pk else None,offset=120*min(abs(i-l) for i in p for l in pk) if p and pk else None,
    false_peak=int(bool(p)) if not pk else None,trend=int(y['trend']==z['trend']),direction=y['trend'],trend_coverage=z['trend']!=None))
  if m=='Uadd':
   t0=path[initnum(k)-1];e=100*(t0['occ']-y['occ']) if t0['occ']!=None else np.nan
   initial.append(dict(**key,begin=e,start_mae=abs(e),start_coverage=t0['occ']!=None))
  if pos:
   for n in range(1,k+1):first.append(dict(**key,n=n,found=int(firsthit!=None and firsthit<=n)))
  for j in 'ABCD':
   if v[j]==None:continue
   c=th[cam,m,j];n=k if c==None else stop_at(path,j,c)
   r=path[n-1];early=n<k;w=losses(r,y)[j]
   stops.append(dict(**key,task=j,enabled=c!=None,k=k,used=n,saved=k-n,early=early,full=v[j],loss=w,extra=w-v[j],harm=int(w>v[j]+eps),avoidable=int(w==1 and v[j]==0) if j!='C' else None,delta_pp=100*(w-v[j]) if j=='C' and r['occ']!=None and z['occ']!=None else None))
 for name,l in [('fixed',rows),('stop',stops),('initial',initial),('trajectory',step),('questions',answers),('first',first)]:
  pd.DataFrame(l).to_csv(D/f'{name}{b}.csv.gz',index=False)
 f=pd.DataFrame(rows);assert len(f)==56*7*3 and len(answers)==5040
 for key,g in f.groupby(['uid','seed']):
  assert len(g)==7 and g.k.nunique()==1
 print('PASS',b,len(step),len(answers),len(rows),len(stops))
 print(f.groupby(['cam','m']).mean(numeric_only=True).groupby('m').mean()[['A','B','C','D','cover','peak']])
if __name__=='__main__':evaluate(int(sys.argv[1]))
