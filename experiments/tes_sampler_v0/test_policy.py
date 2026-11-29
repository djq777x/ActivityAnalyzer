import json,sys,unittest
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'src'))
from tes_sampler import normalize,resolve,select

class PolicyTests(unittest.TestCase):
    def test_budget_and_determinism(self):
        cfg=json.loads((HERE/'config.json').read_text(encoding='utf-8-sig'))
        prompts=json.loads((HERE/'clip_prompts.json').read_text(encoding='utf-8-sig'))
        ts=np.arange(0,600,5)
        for q,prompt in prompts.items():
            self.assertEqual(resolve(prompt),q)
            for m in ('B6','B7','B8','B9','A4','A5','A6','Fixed+GR'):
                for k in (6,12,24,48):
                    args=(m,prompt,ts,np.ones(120)*.5,ts,k,cfg)
                    chosen,trace=select(*args)
                    self.assertEqual(len(set(chosen)),k)
                    self.assertEqual(chosen,[r[0] for r in trace])
                    self.assertEqual(chosen,select(*args)[0])
    def test_constant_and_missing(self):
        np.testing.assert_array_equal(normalize([1,1]),[.5,.5])
        with self.assertRaises(ValueError):normalize([1,np.nan])
        with self.assertRaises(ValueError):resolve('unsupported')

if __name__=='__main__':unittest.main()
