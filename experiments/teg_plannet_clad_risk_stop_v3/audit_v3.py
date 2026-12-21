from stop import *
import ast
dest=root if tag=='subject' else root/'video_only'
params=pd.read_csv(dest/'threshold_choices.csv')
old=pd.read_csv(O/'stopped_queries.csv').query("subset=='test'").set_index(['video','target','task','budget','seed'])
a=[];b=[];cnt=0
for k,z,steps in load('normal'):
 if k['part']!='test':continue
 if k['weight']==0:
  row=old.loc[tuple(k[l] for l in old.index.names)]
  j,why=truncate(steps,k['task'],row.price,row.tol)
  assert z[j]['windows']==json.loads(row.windows) and why==row.reason
  a.append(dict(**k,reason=why,loss=z[j]['loss'],fraction=z[j]['fraction'],used=z[j]['used'],tsr=success(z[j],k['task'])))
 for w in [k['weight']]:
  t=ast.literal_eval(params[(params['mode']=='normal')&(params.scope=='unified')&(params.rule=='S7')&(params.weight==w)&(params.tol==.03)].setting.item())
  j=next((i for i,x in enumerate(values(z,steps)) if decide('S7',t,x,k['task'])),len(steps))
  u=z[j];early=j<len(steps)
  why='budget' if not early else 'no_evidence' if not u['positive'] else 'provisional'
  b.append(dict(**k,reason=why,achieved=success(u,k['task']),rounds=j,first=z[0]['used'],maximum=z[-1]['used'],used=u['used'],fn=u['fn'],fp=u['fp'],tp=u['tp'],fragmented=u['fragmented'],actual=u['loss'],final=z[-1]['loss'],duplicate_cancel=u['exact_cancel'],r=steps[j]['R'] if early else None))
pd.DataFrame(a).to_csv(dest/'v1_exact.csv',index=False)
pd.DataFrame(b).to_csv(dest/'S7_audit.csv',index=False)
print(tag,len(a),len(b),pd.DataFrame(a)[['loss','fraction','tsr']].mean(),scale)

