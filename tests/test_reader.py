import json
from pathlib import Path
import cv2,numpy as np
from src.video_reader import VideoReader
from src.config import load_config

def make_video(path,fps=17,length=12.7):
 w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(320,180))
 assert w.isOpened()
 for i in range(round(fps*length)):
  frame=np.full((180,320,3),50,np.uint8)
  if i>=fps*3:
   x=20+(i*3)%180; cv2.rectangle(frame,(x,50),(x+12,62),(240,240,240),-1)
  w.write(frame)
 w.release()

def test_pts_sampling_no_drift_and_tail(tmp_path):
 p=tmp_path/'moving.mp4';make_video(p)
 c=load_config(); c.update(observation_fps=5,width=320,height=180)
 reader=VideoReader(p,c,end=12.7); timestamps=[t for t,frame in reader]
 assert abs(len(timestamps)-64)<=1
 assert all(a<b for a,b in zip(timestamps,timestamps[1:]))
 assert all(0<=t-i/5<1/17+1e-5 for i,t in enumerate(timestamps))
 assert timestamps[-1]>12.4
 resumed=[t for t,_ in VideoReader(p,c,start=9.8,end=12.7)]
 assert np.allclose(resumed,[t for t in timestamps if t>=9.8-1e-7])

def test_window_invalid_gap_and_tail():
 from src.experiment_manager import aggregate
 c=load_config()
 assert aggregate(0,[],12.7,c)['valid'] is False
 row=aggregate(2,[{'t':10+i/5,'global_score':.1} for i in range(14)],12.7,c)
 assert row['duration']==2.6999999999999993 and row['valid']
 row=aggregate(1,[{'t':5+i/5,'gap':i==3} for i in range(25)],12.7,c)
 assert not row['valid']
