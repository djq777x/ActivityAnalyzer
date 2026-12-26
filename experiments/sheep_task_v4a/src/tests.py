from reference import *
def test():
 def make(z,known=True):return (z,known,123,11)
 def sim(h):return view(h,(1,5,0),True)
 a=make([(3,5,.91),(4,5,.71)]);b=make([(5,8,.92)])
 s=sim({0:a,1:b})
 assert s['runs']==[(3,8)] and s['ret'][:2]==(3,8) and s['bins'][0]==.5
 assert s['frames']==246 and s['calls']==22 and s['peak'] is None
 assert len(sim({0:a,2:make([(10,12,.88)])})['runs'])==2
 assert len(sim({0:a,1:make([]),2:make([(10,12,.88)])})['runs'])==2
 assert hit((0,.5),[(0,1)]) and not hit((0,2),[(0,5)])
 pos=sim({i:make([(5*i,5*i+5,.8)]) for i in range(120)})
 assert pos['occ']==1 and pos['peak']==() and pos['trend']==0
 neg={i:make([]) for i in range(120)}
 assert sim(neg)['yes'] is False
 neg[2]=make([],False);assert sim(neg)['yes'] is None
 del neg[90];del neg[91];assert sim(neg)['yes'] is None
 assert peaks([.5,.5,.4,.4,.4])==(0,1) and trend(.1,.2)==1
 assert len(stratify([1,2],4,random.Random(42)))==2 and initnum(0)==0
 assert not stratify([1,2],0,random.Random(42))
 print('synthetic OK')
def smoke():
 inputs,ker=read('inputs');bank=read('observed');orig=gold();r=random.Random(452)
 for uid in ['Q03','Q09']:
  d=inputs[uid]
  for m in cfg['methods']:
   got=[]
   def ask(i):got.append(i);return bank[uid][i]
   z=plan(d,m,20,42,ker,ask)
   assert len(got)==len(set(got))==24
   blind={i:(v if i in got[:12] else r.choice(list(bank[uid].values()))) for i,v in bank[uid].items()}
   orig[uid]['events']=[(r.random(),r.random()+100)]
   repeat=plan(d,m,20,42,ker,blind.__getitem__)
   assert repeat[:12]==z[:12] and repeat[12]['i']==z[12]['i']
  print(d['cam'],'7 methods, perturbation OK')
 # Check independent E5 reimplementation against upstream, after isolation test.
 sys.path.insert(0,str(Path('../sheep_decision_v3/src').resolve()))
 from reconstruct import rebuild
 for uid,d in inputs.items():
  h=bank[uid];v=view(h,d['rule'],True)
  p,holes=rebuild([z for i in h for z in h[i][0]],h,d['rule'])
  assert tuple(v['env'])==p
  assert abs(length(p,0,600)-length(holes,0,600)-length(v['runs'],0,600))<1e-5
 print('E5 x60 OK')
if __name__=='__main__':test();smoke()
