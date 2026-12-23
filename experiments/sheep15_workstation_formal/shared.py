"""Secondary experiment: one cold setup shared across independent queries.
No fine output reuse. Repeat the first query at the end with warm models.
"""
from online import *
def main():
 v=sorted(videos)[0][:-4];path=V/(v+'.mp4');q='walking';k=24
 t=time.perf_counter;start=t()
 with tempfile.TemporaryDirectory() as work:
  cheap.C=cheap.R=Path(work)
  model=cheap.setup();meta=cheap.scan(path,model)
  with np.load(Path(work)/(v+'.npz')) as src:data=src['G'],src['L'],src['clip']
  cold=t()-start
  net=load_net(v[:3],42)
  z=pd.read_csv(H/'thresholds.csv')
  th=json.loads(z[(z.file==f'{v[:3]}_42_A2_TES_True')&(z.rule=='S7')&(z.scope=='all')&(z.tol==.03)].thresholds.item())
  a=vision.load(path)
  import live_tool
  live_tool.reader=reader
  torch.cuda.synchronize();load=t()-start-cold;records=[];paths=[]
  for j in [0,1,2,0]:
   tic=t();obs={};seen=[];counters=[]
   def ask(w):
    if w not in obs:
     a.probs.clear();pred,m=a.observe(int(w));torch.cuda.synchronize()
     seen.append(int(w));obs[w]=evidence(pred,q);counters.append(m)
    return obs[w]
   e=Env(v,q,data,ask)
   h,tr=walk(e,k,j,'TES',net,True,th);p,_=e.view(h)
   assert seen==list(h)
   answer=[bool(p),len(p),p][j];torch.cuda.synchronize();wall=t()-tic
   records.append(dict(video=v,target=q,task=jobs[j],index=len(records),k=k,seed=42,windows=seen,used=len(h),shared_feature_s=cold,shared_init_s=load,query_s=wall,**pd.DataFrame(counters).sum().to_dict()))
   paths.append((h,p))
   if len(records)==3:total=t()-start
   print(j,wall,flush=True)
  lib=library(v)
  for j,(h,p) in enumerate(paths):
   e=Env(v,q,data,lambda i:evidence(lib[i]['preds'],q))
   ref=walk(e,k,j%3,'TES',net,True,th)[0]
   records[j].update(equal_path=ref==h,equal_intervals=e.view(h)[0]==p,three_total_s=total,**assess(p,tuple(events(v,q)),j%3))
  pd.DataFrame(records).to_csv(H/'online_shared.csv',index=False)
  text=f"""### 多问题共享与暖启动补测

首个预定片段 {v}，Walking，20% 上限，A2 联合停止。串行依次运行有无、计数、定位，低成本全片扫描与加载共 {cold:.2f} 秒，其余模型与配置初始化 {load:.2f} 秒。每题独立解码并重跑全部所选窗的专业视觉工具。三题墙钟共 {total:.2f} 秒，含初始化平均每题 {total/3:.2f} 秒。证据库只在计时结束后用于核验。

最后用驻留模型重复第一题，耗时 {records[3]['query_s']:.2f} 秒，相对同进程首题执行段 {records[0]['query_s']:.2f} 秒，两次轨迹及场景预测一致性为 {paths[0]==paths[3]}。重复运行不计入三题总时长。仅单片示例，不能用该均摊值和独立冷启动作加速比较。详见 online_shared.csv。
"""
  (H/'shared_summary.md').write_text(text,encoding='utf8')
if __name__=='__main__':main()
