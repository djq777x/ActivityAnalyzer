from policy import *
import pandas as pd
def save(df,name):df.to_csv('summary/'+name+'.csv',index=False,float_format='%.8g')
def hit(ret,t,f=.5):
 if not ret:return False
 x,y=ret[:2]
 return any(min(b,y)-max(a,x)+eps>=f*max(min(b-a,5),y-x) for a,b in t)
def gold():
 out={}
 for x in json.loads((D/'facts.json').read_text()):
  g=x['events'];bins=[length(g,i*120,i*120+120)/120 for i in range(5)]
  out[x['group']]=dict(**x,bins=bins,occ=sum(bins)/5,peak=peaks(bins),trend=trend(length(g,0,300)/300,length(g,300,600)/300))
 return out
def losses(z,y):
 t=y['events']
 return dict(A=int(z['yes']!=bool(t)),B=int(not hit(z['ret'],t)) if t else None,C=1 if z['occ'] is None else abs(z['occ']-y['occ']),D=int(z['peak']!=y['peak']))
def audit4():
 inputs,ker=read('inputs');bank=read('observed');ideal=read('ideal')
 rows=[];access=[];lines={};raw=[]
 with (D/'gold.jsonl').open('w',encoding='utf8') as f:
  for uid,y in gold().items():
   d=inputs[uid];q=d['q'];g=y['events'];ok=not y['excluded']
   for j,ans in zip('ABCD',[bool(g),g,y['occ'],[y['peak'],y['trend']]]):
    print(json.dumps(dict(question_id=uid+j,complete=ok,reason=y['excluded'],answer=ans if ok else None,evidence=g)),file=f)
   z=view(bank[uid],d['rule'],True);w=view(ideal[uid],(1,0,0),True)
   rows.append(dict(cam=d['cam'],q=q,valid_events=y['valid'],unknown=int(not ok),positive=int(ok and bool(g)),negative=int(ok and not g),flat=int(ok and not y['peak']),constant=int(ok and max(y['bins'])-min(y['bins'])<eps),peak=int(ok and bool(y['peak'])),old=hit(z['old'],g) if ok and g else None,new=hit(z['ret'],g) if ok and g else None,ideal=hit(w['ret'],g) if ok and g else None))
   orig=[a for r in bank[uid].values() for a in r[4]];raw+=orig
   atomic=[a for r in bank[uid].values() for a in r[0]]
   lines[uid]=dict(atoms=atomic,runs=z['runs'],envelope=z['env'])
   for a,b in g:
    def overlap(x):return max(0,min(x[1],b)-max(x[0],a))
    def test(p):return any(hit(r,[(a,b)]) for r in p)
    def can(z):return test(stretch(x,z['runs']) for x in z['kept'] if overlap(x))
    good=can(z)
    why='reachable' if good else 'no_classifier' if not any(overlap(x) for r in bank[uid].values() for x in r[5]) else 'other_class_only' if not any(map(overlap,atomic)) else 'duration' if not any(overlap(x) and x[1]-x[0]+eps>=min(b-a,5)/2 for x in z['runs']) else 'offset'
    access.append(dict(q=q,raw=int(test(orig)),atomic=int(test(atomic)),new=int(good),ideal=int(can(w)),why=why))
 write('full',lines)
 r=pd.DataFrame(rows)
 for key in ['cam','q']:
  save(r.groupby(key).sum(numeric_only=True).reset_index(),'qa_'+key)
 save(r.groupby('q')[['old','new','ideal']].mean().reset_index(),'returned')
 a=pd.DataFrame(access);save(a.groupby('q').agg(events=('raw','size'),**{k:(k,'sum') for k in ['raw','atomic','new','ideal']}).join(pd.crosstab(a.q,a.why)).reset_index(),'reach')
 print(len(raw),max(y-x for x,y,c in raw),r.sum(numeric_only=True),a.sum(numeric_only=True))
if __name__=='__main__':audit4()
