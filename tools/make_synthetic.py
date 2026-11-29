"""明确标识为合成验证，不用于真实实验结论。"""
import sys
from pathlib import Path
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
root=Path(__file__).resolve().parents[1]; d=root/'tests'/'fixtures'; d.mkdir(parents=True,exist_ok=True)
p=d/'synthetic_motion_30s_17fps.mp4'
w=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'mp4v'),17,(640,360))
rng=np.random.default_rng(42); base=rng.integers(30,80,(360,640,3),dtype=np.uint8)
for i in range(510):
 t=i/17; f=base.copy()
 if 5<=t<15:
  x=30+int(t*35)%180; cv2.rectangle(f,(x,110),(x+20,130),(240,240,240),-1)
 elif 15<=t<25:
  f=np.roll(f,int(t*30)%640,axis=1)
 elif t>=25: f=np.clip(f.astype(int)+90,0,255).astype(np.uint8)
 w.write(f)
w.release(); print(p)
