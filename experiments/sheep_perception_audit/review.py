from base import *
types=dict(A='无跟踪输入',B='有检测无有效轨迹',C='轨迹总行数不足 6',D='轨迹未成序列',OK='有分类输出对照',LY='卧躺与标注冲突',ST='站立与标注冲突',HC='高分与标注冲突',MATCH='焦点多标签一致',MISS='无行为输出')
g=gold();rows=[]
for x in cases():
 v=x['v'];k=x['kind'];i=x['i'];n=x['code'];t=(x['a']+x['b'])/2
 a=[q for q in names if any(l<=t<r for l,r in g[v][q])]
 z=atoms(v,i);b=[q for q in names if any(w['q']==q and w['a']<=t<w['b'] for w in z)]
 if k=='MATCH':assert (a==b)==x['exact']
 w=read(v,i)['runtime']
 def words(z,other):return '、'.join([cn[s] for s in z]) or other
 track='w%d / %d'%(i,x['id']) if x['id'] else ''
 if not track and w['tracks'] and boxes(v,i).exists():track=f"w{i} / "+','.join(map(str,sorted({m[5] for f in readbox(v,i)['track'] for m in f})))
 r=dict(**x,gt=words(a,'无标注事件'),pred=words(b,'无行为输出'),tags=[cn[h] for h in names if h in a+b],focus=cn.get(x['q'],'无输出'),track=track,at=t,cam=v[:3],reason='仅目标行为一致' if x.get('exact')==False else types[k],file=f'media/{n}.mp4',pic=f'stills/{n}.jpg',crop=f'detail/{n}.mp4' if v.startswith('D16') else '',panel=f'roi/{n}.jpg' if k=='A' else '',updates=w['tracker_calls'],tracks=w['tracks'],pieces=len(z))
 rows.append(r)
jwrite(D/'review.json',rows)
html=Path('page.txt').read_text(encoding='utf8')
(D/'index.html').write_text(html.replace('RECORD_DATA',json.dumps(rows,ensure_ascii=False)),encoding='utf8')
print(len(rows),len(set(x['code'] for x in rows)))
