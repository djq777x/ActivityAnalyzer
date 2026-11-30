"""Numerical edge cases, exact interval accounting and greedy marginal checks."""
import unittest
import numpy as np
from select_windows import HERE
from tes_sampler.math_sampling import norm,fuse,residual,hj,sample,uniform,runs
import json
class Checks(unittest.TestCase):
    def test_degeneracies(self):
        g=np.linspace(0,1,120)
        self.assertFalse(norm(np.ones(120)).any())
        for rule in ['critic','equal','entropy']:
            s,w,why=fuse(np.zeros((120,3)),rule)
            self.assertEqual(why,'no_valid_column')
            s,w,why=fuse(np.column_stack([g,g*0,g*0]),rule)
            np.testing.assert_allclose(w,[1,0,0])
        _,w,_=fuse(np.column_stack([g,g]),'critic');np.testing.assert_allclose(w,[.5,.5])
        r,a,b=residual(g*0,g);np.testing.assert_allclose(r,np.maximum(0,g-g.mean()))
        h,j,zero=hj(g*0,g*0,g*0);self.assertAlmostEqual(h,1);self.assertAlmostEqual(j,0);self.assertTrue(all(zero))
    def test_greedy(self):
        cfg=json.loads((HERE/'config.json').read_text(encoding='utf-8-sig'))
        s=norm(np.random.default_rng(42).uniform(size=120))
        z=np.arange(120);kernel=np.maximum(0,1-abs(z[:,None]-z)/3)
        trace,kg,_=sample(s,12,.5,0,'half','facility',cfg)
        A=uniform(120,kg)
        def objective(g):return float(s@kernel[:,g].max(1))
        for i,_,gain,_,_ in trace[kg:]:
            before=objective(A)
            gains=[objective(A+[j])-before if j not in A else -np.inf for j in z]
            self.assertAlmostEqual(gain,max(gains));self.assertAlmostEqual(gain,gains[i]);A.append(i)
        self.assertEqual(runs([0,1,3,6,7]),[(0,1),(3,3),(6,7)])
if __name__=='__main__':unittest.main()
