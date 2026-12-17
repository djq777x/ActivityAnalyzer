from hybrid_decision_policy import *
env=environment(D01)
llm=Qwen()
for v,t,l,h,u in tests(llm,[D01]):print(u,parse(llm,u),flush=True)
b=env.seed('P3',6,12)
q=('location',0,600)
while b.s['remaining']:
 moves=br.options(b.s)[0]
 rank,msg,errors=propose(llm,b.s,moves,env,q)
 j,_,info=choose(network(D01,'A2'),env,b.s,q,moves,rank[:3],False)
 print(rank,moves[j],info,flush=True)
 b=b.child(moves[j])
print(answer(llm,b.s,q))

