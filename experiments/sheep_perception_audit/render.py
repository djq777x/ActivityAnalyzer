from base import *
import cv2 as cv,re,tempfile
cv.setNumThreads(2)
GT=gold()
geo=json.loads((D/'geometry.json').read_text())
C=dict(zip(names,[(77,234,103),(20,230,255),(255,143,48),(244,95,211)]))
white=(241,244,248);gray=(172,174,178);red=(75,70,255);cyan=(245,221,80)
def put(im,s,x,y,c=white,size=.57):
 cv.putText(im,s,(x,y),0,size,(7,11,18),4,cv.LINE_AA)
 cv.putText(im,s,(x,y),0,size,c,1,cv.LINE_AA)
def jpg(f,im):
 cv.imencode('.jpg',im,[1,93])[1].tofile(str(f))
def writer(f,sz):
 return subprocess.Popen([ff,'-loglevel','error','-nostdin','-y','-f','rawvideo','-s',sz,'-pix_fmt','bgr24','-r','10','-i','pipe:0','-c:v','libx264','-threads','3','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(f)],stdin=subprocess.PIPE)
def frames(v,a,b):
 t=pts(v);l,r=map(int,np.searchsorted(t,[a,b]))
 cmd=[ff,'-hide_banner','-nostats','-nostdin','-threads','3','-ss',str(a),'-i',str(src(v)),'-map','0:v','-vf','showinfo=checksum=0','-frames:v',str(r-l),'-fps_mode','passthrough','-pix_fmt','bgr24','-f','rawvideo','pipe:1']
 with tempfile.TemporaryFile(dir=D) as log,subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=log) as p:
  for j in range(l,r):
   yield j,t[j],np.frombuffer(p.stdout.read(2560*1440*3),np.uint8).reshape(1440,2560,3)
  assert p.wait()==0
  log.seek(0)
  z=[int(x)/90000+a for x in re.findall(rb'\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:',log.read())][:r-l]
  assert np.allclose(z,t[l:r],atol=.00002,rtol=0)
def poly(v,r):return np.rint(np.array(geo[v[:3]])*[2560*r,1440*r]).astype(np.int32)
def panel(x,im,t,full,d,tr):
 out=[]
 for num,(desc,bb) in enumerate([('Original',[]),('ROI polygon',[]),('Independent full-frame detector',full),('Masked detector',d),('ByteTrack input',d),('Final tracks / NO BEHAVIOR OUTPUT',tr)]):
  u=cv.resize(im,(800,450));p=poly(x['v'],.3125)
  if num>=3:
   mask=np.zeros(u.shape[:2],np.uint8);cv.fillPoly(mask,[p],255);u[mask==0]//=5
  if num!=0:cv.polylines(u,[p],True,cyan,2)
  for box in bb:
   a,b,c,e=np.rint(np.array(box[:4])*.3125).astype(int)
   cv.rectangle(u,(a,b),(c,e),(88,236,129),2)
   put(u,'%.2f'%box[4],a,b,white,.44)
  put(u,f"{x['code']}  {t:.3f}s   {desc}   n={len(bb)}",12,26)
  out.append(u)
 jpg(D/'roi'/(x['code']+'.jpg'),np.vstack([np.hstack(out[j:j+2]) for j in (0,2,4)]))
def rect(b):return tuple(np.rint(np.array(b[:4])*.6).astype(int))
def focus_crop(im,tr,x,t):
 f=next((b for b in tr if b[5]==x['id']),None)
 if f is None:
  u=np.full((480,640,3),23,np.uint8);put(u,'NO TRACK ON THIS FRAME',150,250)
 else:
  a,b,c,d=map(int,f[:4]);r=max(104,int((c-a)*.78),int((d-b)*1.01));h=round(.75*r)
  l=max(0,(a+c)//2-r);y=max(0,(b+d)//2-h)
  u=im[y:min(y+2*h,1440),l:min(l+2*r,2560)].copy()
  cv.rectangle(u,(a-l,b-y),(c-l,d-y),cyan,2)
  u=cv.resize(u,(640,480))
 put(u,"%s   %.3fs   w%d / ID %d"%(x['code'],t,x['i'],x['id']),13,28)
 ok=x['a']<=t<x['b']
 put(u,"%s %.3f   [%.3f, %.3f) %s"%(x['q'],x['c'],x['a'],x['b'],'ACTIVE' if ok else 'off'),13,462,C[x['q']] if ok else gray)
 return u
def draw(x,im,t,i,d,tr,z):
 v=x['v'];out=np.full((1080,1920,3),(30,22,15),np.uint8)
 u=out[:864,:1536];cv.resize(im,(1536,864),dst=u)
 cv.polylines(u,[poly(v,.6)],True,cyan,2)
 gt=[q for q in names if any(a<=t<b for a,b in GT[v][q])]
 active=sorted([w for w in z if w['a']<=t<w['b']],key=lambda w:-w['c'])
 pred=[q for q in names if any(w['q']==q for w in active)]
 conflict=[q for q in names if (q in gt)!=(q in pred)]
 by={}
 for w in active:by.setdefault(w['id'],[]).append(w)
 for box in d:
  a,b,c,e=rect(box);cv.rectangle(u,(a,b),(c,e),gray,1);put(u,'d%.2f'%box[4],a,e-2,white,.39)
 for box in tr:
  k=box[5];a,b,c,e=rect(box);w=by[k][0] if k in by else None
  col=C[w['q']] if w else gray
  cv.rectangle(u,(a,b),(c,e),col,2)
  if i==x['i'] and k==x['id']:cv.rectangle(u,(a-4,b-4),(c+4,e+4),white,2)
  lbl=f"#{k} "+("%s %.2f"%(w['q'],w['c']) if w else '--')
  put(u,lbl,min(1400,max(a,2)),max(16,b-4),col,.48)
 put(out,f"{x['code']}    {v}    {int(t//60):02}:{t%60:06.3f}    {t:.3f} s    w{i}    |    Det {len(d)}    Track {len(tr)}    Behavior IDs {len(by)}",22,899,white,.82)
 put(out,'Scene GT     '+(', '.join(gt) or '--'),22,942,white,.78)
 put(out,'Segments    '+(', '.join(pred) or 'NO BEHAVIOR OUTPUT'),22,985,cyan if pred else gray,.78)
 put(out,'Conflict       '+(', '.join(conflict) if pred else 'UNKNOWN / NO OUTPUT'),22,1029,red if conflict or not pred else white,.76)
 put(out,'d = detection confidence   |   ROI cyan   |   white outline = focus ID   |   local tracks reset every 5s   |   box shows top active score',22,1067,gray,.6)
 for j,q in enumerate(names):put(out,q,946+(j%2)*210,947+(j//2)*42,C[q],.78)
 put(out,'ACTIVE SEGMENTS   /   seconds',1551,32,cyan,.64)
 put(out,'ID     class       p       start       end',1551,65,white,.56)
 for j,w in enumerate(sorted(active,key=lambda r:(r['id'],r['a']))):
  if j>=47:break
  k=w['id'];y=94+j*20
  for dx,s in [(0,str(k)),(45,w['q']),(144,'%.3f'%w['c']),(211,'%.3f'%w['a']),(292,'%.3f'%w['b'])]:
   put(out,s,1551+dx,y,C[w['q']],.466)
 if len(active)>47:put(out,'+ %d more (see intervals CSV)'%(len(active)-47),1552,1035)
 if not by:put(out,'NO BEHAVIOR OUTPUT',1552,105,gray,.74)
 put(out,'Segment support, not frame labels',1552,1065,gray,.55)
 return out
def run(x):
 v=x['v'];i=x['i'];n=x['code'];s=x['start'];e=x['end'];tt=pts(v)
 out=D/'media'/(n+'.mp4');dt=D/'detail'/(n+'.mp4')
 if out.exists():return
 ids=range(s//5,e//5)
 while not all(boxes(v,j).exists() for j in ids):time.sleep(4)
 bb={j:readbox(v,j) for j in ids};z={j:atoms(v,j) for j in ids}
 full=json.loads((D/'roi'/(n+'.json')).read_text()) if x['kind']=='A' else None
 j0=int(np.argmax(list(map(len,full)))) if full and any(full) else len(bb[i]['det'])//2
 targets=np.searchsorted(tt,np.arange((e-s)*10)/10+s)
 targets=np.minimum(targets,np.searchsorted(tt,e)-1)
 mid=min(targets,key=lambda j:abs(tt[j]-(x['a']+x['b'])/2))
 p=writer(out.with_suffix('.part.mp4'),'1920x1080')
 f=writer(dt.with_suffix('.part.mp4'),'640x480') if n.startswith('D16') else None
 cnt=0;nc=0
 for j,t,im in frames(v,s,e):
  w=int(t//5);k=j-np.searchsorted(tt,w*5)
  d=bb[w]['det'][k];tr=bb[w]['track'][k]
  if full and k==j0:panel(x,im,t,full[k],d,tr)
  if j not in targets:continue
  u=draw(x,im,t,w,d,tr,z[w]);p.stdin.write(u);cnt+=1
  if j==mid:jpg(D/'stills'/(n+'.jpg'),u)
  if f and w==i:
   crop=focus_crop(im,tr,x,t);f.stdin.write(crop);nc+=1
   if j==mid:jpg(dt.with_suffix('.jpg'),crop)
 assert cnt==10*(e-s)
 if f:
  f.stdin.close();assert f.wait()==0 and nc==50;dt.with_suffix('.part.mp4').replace(dt)
 p.stdin.close();assert p.wait()==0;out.with_suffix('.part.mp4').replace(out)
 print(n,cnt,nc,flush=True)
if __name__=='__main__':
 for x in cases():run(x)
