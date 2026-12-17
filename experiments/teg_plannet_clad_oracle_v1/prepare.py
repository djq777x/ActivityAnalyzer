from pathlib import Path
import sys,os
O=Path(__file__).resolve().parent
A=O.parent/'clad_sampling'
sys.path.insert(0,str(A))
root=Path(os.getenv('CLAD_ROOT','C:/CLAD_Experiment'))
sys.path[:0]=[str(root/'modules'),str(Path(os.environ['LOCALAPPDATA'])/'TEG-PlanNet/deps')]
os.environ.setdefault('TEG_CLIP',str(Path(os.environ['LOCALAPPDATA'])/'TEG-PlanNet/ViT-B-32.pt'))
exec((A/'reproduce.py').read_text(encoding='utf8').split("h='40d365")[0],{})
import audit as au,run as r,pandas as pd,numpy as np
au.OUT=root/'oracle_audit';au.cv2.setNumThreads(2)
md,paths,ev,tasks,raw=au.audit()
old=pd.read_csv(A/'results/video_metadata.csv').set_index('video')
assert len(paths)==62 and all(md.loc[v,'sha256']==old.loc[v,'sha256'] for v in paths)
features,text,_,config=r.setup(tasks)
events=[];low=[]
for j,v in enumerate(sorted(paths)):
 path,pts=au.prepare(v,paths[v],md)
 events.append(au.seconds(v,md,pts,ev))
 im,g,_=features(path)
 assert len(g)==int(old.loc[v,'duration']//5)
 for t,vec in zip(tasks,text):
  c=r.norm((im@vec).mean(1))
  low.extend((v,t,i,x,y) for i,(x,y) in enumerate(zip(g,c)))
 print(j+1,v,len(g),flush=True)
df=pd.concat(events)
ref=pd.read_csv(A/'results/normalized_events.csv')
keys=['video','task','start','end','rule']
pd.testing.assert_frame_equal(df[keys].sort_values(keys).reset_index(drop=True),ref[keys].sort_values(keys).reset_index(drop=True),check_dtype=False)
assert len(df[df.rule=='majority'])==378
pd.DataFrame(low,columns=['video','task','i','G','C']).to_csv(root/'oracle_features.csv',index=False)
print('matched',len(df),config)
