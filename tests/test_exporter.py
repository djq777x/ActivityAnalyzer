import json
import cv2,numpy as np,pandas as pd
from src.candidate_exporter import export_candidates,_payload_hash

def test_annexb_mp4_same_hevc_slice_hash():
 # 参数集和起始码封装差异不改变VCL编码内容。
 vcl=b'\x26\x01abcdef';vps=b'\x40\x01params'
 annex=b'\x00\x00\x00\x01'+vps+b'\x00\x00\x01'+vcl
 mp4=len(vps).to_bytes(4,'big')+vps+len(vcl).to_bytes(4,'big')+vcl
 assert _payload_hash(annex,'hevc')==_payload_hash(mp4,'hevc')

def test_original_resolution_copy_and_real_pts(tmp_path):
 source=tmp_path/'motion.avi';writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'MJPG'),17,(96,64))
 for i in range(68):
  f=np.zeros((64,96,3),np.uint8);cv2.rectangle(f,(i%70,20),(i%70+10,30),(200,200,200),-1);writer.write(f)
 writer.release()
 # MJPEG cannot always be muxed in MP4 across FFmpeg builds; use a regular MPEG4 source.
 source=tmp_path/'motion.mp4';writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),17,(96,64))
 for i in range(68): writer.write(np.full((64,96,3),i*3,np.uint8))
 writer.release()
 out=tmp_path/'result';out.mkdir()
 data=pd.DataFrame([dict(candidate_id='copy_test',start=.8,end=1.2,clip_start=.5,clip_end=1.5,grid_scores=json.dumps([.1]*4))])
 result=export_candidates(source,data,out,dict(export_clips=True,export_mode='copy',export_preview=False,grid_rows=2,grid_cols=2))
 row=result.iloc[0]; assert row.export_status=='ok',row.export_error
 assert row.export_width==96 and row.export_height==64
 assert row.actual_start<=.5 and row.actual_end>=1.5-1/17
 assert row.heatmap_path
