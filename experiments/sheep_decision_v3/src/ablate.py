from train import *
def main():
 a=pd.read_csv(folder(6)/'networks.csv');rows=[];gap=[];steps=[]
 for net in a.itertuples():
  m=net.method;model=predictor(net.cam,net.seed,m);th=ast.literal_eval(net.threshold)
  for v,q in itertools.product([v for v in vs if v[:3]==net.cam],cats):
   t=gt(v,q);e=World(v,q,v)
   for k,j in itertools.product(cfg['budgets'],range(4)):
    for stop in [False,True]:
     r,tr=measure(e,k,j,m,t,net.seed,model,th if stop else None)
     r['adaptive']=stop
     if not stop:full=r
     r.update(wrong=int(r['early'] and not r['correct']),avoidable=int(r['early'] and full['correct'] and not r['correct']))
     rows.append(r)
     if m=='N5' and not stop:
      ideal=measure(World(v,q,v,True),k,j,m,t,net.seed,model)[0];gap.extend([r,ideal])
      if v==vs[0] and net.seed==42:steps.extend([dict(target=q,k=k,task=T[j],**x) for x in tr])
  if net.seed==44:print(net.cam,m,flush=True)
 a=pd.DataFrame(rows);a.to_csv(folder(6)/'trajectories.csv.gz',index=False,float_format='%.6g')
 save(6,'example',steps)
 pd.DataFrame(gap).to_csv(folder(4)/'learned.csv.gz',index=False,float_format='%.6g')
 save(6,'ablation',a.groupby(['mode','adaptive','k','task'])[['AE','f30','correct','retrieved','used','early','wrong','avoidable','ms']].mean().reset_index())
 note(6,'N0 原羊只权重，N1 修复后三任务，N2 仅 G，N3 R+G，N4 R+I 无 G 用候选首项，N5 四任务联合，N6 加非并列成对排序。检索将前三任务指示置零，N0/N1 仅外推。按四训练一验证一测试，验证选容许平均可改善量损失不超过 .01 的最大停止数，缺失头跳过。N0 沿用历史阈值。上限100轮，耐心15。ms 含回放状态组织。')
if __name__=='__main__':main()
