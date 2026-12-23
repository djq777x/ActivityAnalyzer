from vision import *
import re
for v in sorted(videos):
 video=V/v;p=L/(video.stem+'.stderr')
 if video.stem=='D15_20260912184209' and not p.exists():
  frames=json.loads(subprocess.check_output([str(Path(ff).with_name('ffprobe.exe')),'-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time','-of','json',str(video)]))
  t=np.array([float(x['best_effort_timestamp_time']) for x in frames['frames']])
  assert len(t)==14800 and abs(np.diff(t).max()-6.801)<.0001
  np.save(L/(video.stem+'.npy'),t-t[0])
 if not p.exists():continue
 s=p.read_text(errors='replace')
 if 'elapsed=' not in s:continue
 raw=np.array([int(i)/90000 for i in re.findall(r'\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:',s)])
 t=pts(video)
 if len(raw)!=len(t):
  assert video.stem=='D15_20260912184209' and np.allclose(raw,t[(t<=450.122)|(t>=456.923)])
  np.save(L/(video.stem+'.npy'),raw)
 else:assert np.allclose(raw,t,atol=1e-6,rtol=0)
 print(video.stem,len(raw),np.diff(raw).max())
