"""Decode exports and verify joins. Only aggregate QA goes into version control."""
from base import *
import cv2 as cv,zipfile,xml.etree.ElementTree as ET,re
from urllib.parse import unquote
cv.setNumThreads(1)
rows=json.loads((D/'review.json').read_text(encoding='utf8'))
assert len(rows)==len({x['code'] for x in rows})==75
assert len(set((x['v'],x['i']) for x in rows))==75
html=(D/'index.html').read_text(encoding='utf8')
assert '羊只行为识别异常检查' in html
assert json.loads(html.split('const data=')[1].split(',$=')[0])==rows
priority=re.findall(r'D\d\d-\d\d',html.split('const priority=')[1].split('\n')[0])
assert len(set(priority))==10 and set(priority)<={x['code'] for x in rows}
(D/'review_check.js').write_text(html.split('<script>')[1].split('</script>')[0],encoding='utf8')
with zipfile.ZipFile('outputs/Sheep15/manual_review.xlsx') as f:
 assert f.testzip() is None
 root0=ET.fromstring(f.read('xl/worksheets/sheet1.xml'))
 ss=[''.join(z.itertext()) for z in ET.fromstring(f.read('xl/sharedStrings.xml'))]
 a=root0.findall('.//{*}row');assert len(a)==76
 val=root0.find('.//{*}dataValidation')
 assert val.attrib['sqref']=='M2:M76' and len(val.find('{*}formula1').text.split(','))==10
 for r,x in zip(a[1:],rows):
  cells={z.attrib['r'][0]:z.findtext('{*}v') for z in r}
  assert not any(cells.get(c) for c in 'MNO')
  assert cells['A']==x['code']
  for col,k in [('K','file'),('L','pic')]:assert Path(cells[col])==(D/x[k]).resolve()
def check(f,n):
 a=cv.VideoCapture(str(f));assert a.isOpened()
 fmt=int(a.get(cv.CAP_PROP_FOURCC)).to_bytes(4,'little').decode()
 assert fmt in ('avc1','h264','H264') and a.get(cv.CAP_PROP_FPS)==10,(f,fmt)
 count=0
 while True:
  ok,b=a.read()
  if not ok:break
  count+=1
 a.release();assert count==n,(f,count,n)
 return count
tot=0;clips=0;pics=0
for x in rows:
 f=D/x['file']
 while not f.exists():time.sleep(3)
 tot+=check(f,10*(x['end']-x['start']));clips+=1
 if x['crop']:
  g=D/x['crop'];tot+=check(g,50);clips+=1
  img=g.with_suffix('.jpg')
  # If the focus instant falls in a track gap, show the closest visible frame
  # from the same active segment as the zoom poster only.
  u=cv.imread(str(img))
  if u[50:180].std()<1 and u[300:390].std()<1:
   cap=cv.VideoCapture(str(g));frames=[]
   for j in range(50):
    ok,im=cap.read();assert ok
    t=x['i']*5+j/10
    if x['a']<=t<x['b']-.05 and im[50:180].std()>4:frames.append((abs(t-x['at']),j,im))
   cap.release()
   if frames:
    dt,j,im=min(frames,key=lambda z:z[0]);print('zoom poster',x['code'],j)
    backup=D/(x['code']+'_mid.jpg')
    if not backup.exists():backup.write_bytes(img.read_bytes())
    cv.imwrite(str(img),im)
 for s in [x['pic'],x['panel'],x['crop'].replace('.mp4','.jpg')]:
  if s:
   assert cv.imread(str(D/s)) is not None;pics+=1
 print('ok',x['code'])
assert (clips,pics,tot)==(115,120,9750)
assert (D/'intervals.csv').exists()
assert len(pd.read_csv(D/'intervals.csv'))==62356
assert len(pd.read_csv(D/'scene_units.csv'))==43152
assert (pd.read_csv(S/'output_stage.csv').windows.sum()==1798)
jwrite(S/'export_checks.json',dict(scenes=len(rows),local_clips=clips-len(rows),playable_h264=clips,pictures=pics,decoded_frames=tot,workbook_records=len(rows),blank_review_fields=len(rows)*3,review_options=10,priority=len(priority)))
print('PASSED',clips,pics,tot)
