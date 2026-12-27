from common import *
import gzip,matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
def main():
 r=pd.read_csv(S/'results.csv')
 methods=['Uadd','L','P','Tadd','U','V3U','T']
 colors=['#425572','#cf4c29','#0e8573','#bc8b33','#387abb','#895b9d','#7d8274']
 plt.rcParams.update({'font.family':'Microsoft YaHei','axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
 fig,axes=plt.subplots(2,2,figsize=(11,7))
 for ax,(metric,title) in zip(axes.flat,[('B','阳性证据命中率 (%)'),('Bneg','阴性误返回率 (%)'),('bal','正负等权参考分 (%)'),('calls','平均行为分类调用次数')]):
  for m,col in zip(methods,colors):
   s=r[(r.rule=='full')&(r.m==m)&(r.scope=='all')].sort_values('b')
   ax.plot(s.b,s[metric]*(100 if metric!='calls' else 1),'.-',ms=9,color=col,label=m)
  ax.set_xticks([10,20,40],['10%','20%','40%']);ax.set_title(title,loc='left');ax.grid(axis='y',alpha=.23)
 fig.subplots_adjust(hspace=.42,top=.86)
 fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=7,loc='upper center',frameon=False)
 fig.savefig(S/'budget.png',bbox_inches='tight',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,5))
 for m,col in zip(methods+['RandomPool'],colors+['#222222']):
  s=r[(r.b==20)&(r.m==m)&(r.scope=='all')].set_index('rule')
  x,y=s.calls,s.bal*100
  ax.scatter(x.full,y.full,color=col);ax.scatter(x.stop,y.stop,facecolor='white',edgecolor=col)
  ax.annotate('',(x.stop,y.stop),(x.full,y.full),arrowprops=dict(arrowstyle='->',color=col))
  ax.text(x.full+3,y.full,m,va='center',color=col)
 ax.set_xlim(670,850);ax.set_xlabel('平均行为分类调用次数');ax.set_ylabel('正负等权参考分 (%)');ax.set_title('20% 预算   |   实心为用满，空心为置信度停止（含未启用折）',loc='left')
 ax.grid(alpha=.18);fig.savefig(S/'cost.png',dpi=160,bbox_inches='tight');plt.close(fig)
 log=[]
 for n in ['20','pool','10','40']:
  with gzip.open(D/f'paths{n}.pkl.gz','rb') as f:paths=pickle.load(f)
  d,_=get('inputs');b=int(n) if n!='pool' else 20
  for (u,s,m),path in paths.items():
   ids=[x['i'] for x in path];k=len(d[u]['ok'])*b//100
   assert len(set(ids))==len(ids)==k and set(ids)<=set(d[u]['ok'])
   if m in cfg['joint']+cfg['priority']:
    assert ids[:p.initnum(k)]==[x[0] for x in p.stratify(d[u]['ok'],p.initnum(k),random.Random(s))]
   assert all(not x['ret'] or 0<x['ret'][1]-x['ret'][0]<=5.000001 for x in path)
  log.append(dict(stage=n,paths=len(paths),windows=sum(map(len,paths.values())),budget_unique='pass',max_clip='pass',initial='pass'))
 save(pd.DataFrame(log),'tests')
 probes=json.loads((D/'model_probe.json').read_text());save(pd.DataFrame(probes),'local_services')
 save(r[(r.scope=='all')&(r.m=='Uadd')&(r.rule=='full')][['b','flat','unchanged_macro','still_acc']].assign(obvious_peak_hit=0,no_peak_false_alarm=0),'constant')
 if (S/'gpu_check.csv').exists():
  assert pd.read_csv(S/'online.csv').match.all()
  g=pd.read_csv(S/'gpu_check.csv')
  print('GPU validated',g.n.sum(),g.prediction.sum())
 print(log)
if __name__=='__main__':main()
