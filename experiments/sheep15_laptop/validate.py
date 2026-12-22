"""Recompute published results from aggregate-free rows. No raw video, labels or weights needed."""
from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
D=Path(__file__).resolve().parent;O=D/'results'
def read(name):return pd.read_csv(O/(name+'.csv'))
def main():
 for f,digest in json.loads((O/'frozen.json').read_text()).items():
  assert hashlib.sha256((O/f).read_bytes()).hexdigest()==digest
 a=read('decisions');p=read('plans');b=read('sampling');e=read('event_coverage');w=read('window_check');v=read('per_video_task')
 key=['video','task','budget','method']
 assert not a.duplicated(key+['window']).any()
 assert len(w)==1800 and w.valid.sum()==1798 and w.frames.sum()==read('runtime').nframes.sum()
 assert len(a)==len(p)*28 and len(p)==2160 and len(v)==len(p)
 assert (a.end-a.start==5).all() and (a.start==a.window*5).all()
 assert a.window.between(0,119).all() and len(e)==e.event.nunique()*18 and len(read('mounting'))==72
 sets={k:sorted(sub.window) for k,sub in a.groupby(key)}
 assert not set(zip(w[~w.valid].video,w[~w.valid].window)).intersection(zip(a.video,a.window))
 for r in p.itertuples():
  ix=sets[(r.video,r.task,r.budget,r.method)]
  assert len(ix)==r.k==120*r.budget and r.union_s==r.k*5 and sorted(map(int,r.ids.split()))==ix
 for r in e.itertuples():
  ix=sets[(r.video,r.task,r.budget,r.method)]
  t=sum(max(0,min(5*i+5,r.end)-max(5*i,r.start)) for i in ix)
  assert np.isclose(t,r.selected_s) and (t>0)==r.selected_hit
 for r in b.itertuples():
  z=e[(e.budget==r.budget)&(e.method==r.method)]
  assert len(z)==e.event.nunique() and z.selected_hit.sum()==r.hits and np.isclose(r.ER,z.selected_hit.mean())
  assert np.isclose(z.selected_s.sum()/(z.end-z.start).sum(),r.duration_coverage)
  assert np.isclose(r.adjacency,v[(v.budget==r.budget)&(v.method==r.method)].adjacent.sum()/r.pairs)
 print('PASS',len(w),'windows',len(p),'plans',len(a),'decisions',len(e),'event rows')
if __name__=='__main__':main()
