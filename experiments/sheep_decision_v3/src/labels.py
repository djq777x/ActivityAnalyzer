from roll import *
private=P/'private';private.mkdir(exist_ok=True)
def main():
 rows=[]
 for cam in cams:
  samples=[]
  for v,q in itertools.product(vs,cats):
   e=World(v,q,cam);t=gt(v,q)
   for k in cfg['budgets']:
    h=tuple(e.init(k//2,'TES'))
    for step in range(k//2):
     m=e.pool(h)
     if step in [0,k//4]:
      r=state(e,h,t);i=tree3(e,h,k,t)[-1];g=np.stack([r-state(e,h+(a,),t) for a in m])
      for j in range(4):
       x,a=e.encode4(h,k,j,m);samples.append((x,a,[r[j],i[j]],g[:,j]))
       rows.append(dict(test=cam,video=v,target=q,k=k,step=step,task=T[j],R=r[j],I=i[j],**dict(zip(['g1','g2','g3'],g[:,j])),version='repaired' if j<3 else 'retrieval'))
  np.savez(private/(cam+'.npz'),*[np.stack(b) for b in zip(*samples)])
  print(cam,len(samples),flush=True)
 a=pd.DataFrame(rows)
 old=[]
 for v in vs:
  _,_,r,g=torch.load(L/(v+'.multi.pt'),weights_only=True)
  for j in range(len(r)):
   old.append(dict(video=v,task=T[j%3],version='legacy',R=float(r[j,0]),I=float(r[j,1]),**dict(zip(['g1','g2','g3'],g[j,:,0].tolist()))))
 b=pd.concat([a,pd.DataFrame(old)],ignore_index=True)
 save(5,'labels',b)
 s=[]
 for (ver,j),v in b.groupby(['version','task']):
  g=v[['g1','g2','g3']].values.flatten()
  s.append(dict(version=ver,task=j,n=len(v),neg=(g<0).mean(),zero=(g==0).mean(),positive=(g>0).mean(),R=v.R.mean(),I=v.I.mean(),corr_RI=v.R.corr(v.I),corr_RG=v.R.corr(v[['g1','g2','g3']].max(axis=1))))
 save(5,'distribution',s)
 note(5,'原标签取历史 multi.pt。修复版按每折验证选定的规则重建所有状态，仅四个训练机位拟合。每条 TES 轨迹取首轮和中点，原三候选深度三穷举，含不追加。R 为强制判断错误、绝对段数差除八、1−F1@.1 或检索失败。检索返回已选窗中置信度最高的一个预测片段，最长五秒，需覆盖至少一半片段且至少覆盖真值长度与五秒较小值的一半。无真值时惩罚错误返回。I 是 R 可降低量，G 允许负值。')
if __name__=='__main__':main()
