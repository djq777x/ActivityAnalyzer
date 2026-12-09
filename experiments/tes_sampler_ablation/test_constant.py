import numpy as np
import pandas as pd
from run import select
f=pd.DataFrame(dict(window_id=np.arange(12),res_critic=np.ones(12)))
for method,uniform in [('A3',0),('A5',3)]:
    rows,_=select(f,method,.5)
    assert len({r['window_id'] for r in rows})==6
    assert [r['stage'] for r in rows]==['uniform']*uniform+['facility']*(6-uniform)
    idx=np.arange(12)
    kernel=np.maximum(0,1-abs(idx[:,None]-idx)/3)
    chosen=[]
    for r in rows:
        before=kernel[:,chosen].max(1).sum() if chosen else 0
        chosen.append(r['window_id'])
        if r['stage']=='facility':
            assert np.isclose(kernel[:,chosen].max(1).sum()-before,r['gain'])
print('constant facility tests passed')
