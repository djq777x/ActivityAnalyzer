"""真实文件/子进程集成验证：合成视频用于验证工程，不作实验结论。"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class ResumeIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='activity_resume_test_')
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.video = self.work/'synthetic_30s.avi'
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*'MJPG'), 10, (128,96))
        self.assertTrue(writer.isOpened())
        rng = np.random.default_rng(42)
        base = rng.integers(20,80,(96,128,3),dtype=np.uint8)
        for i in range(300):
            frame=base.copy()
            if i >= 30:
                x = 8+(i*2)%96
                cv2.rectangle(frame,(x,30),(x+15,45),(230,230,230),-1)
            writer.write(frame)
        writer.release()
        self.config = self.work/'config.json'
        self.config.write_text(json.dumps(dict(width=128,height=96,observation_fps=5,
            window_seconds=5,grid_rows=8,grid_cols=8,review_count=1,random_review_count=1,
            export_clips=False,methods=['global','local','flow','fusion'])),encoding='utf-8')
        self.worker = self.work/'worker.py'
        self.worker.write_text(
            'import sys,time\n'
            'sys.path.insert(0,sys.argv[1])\n'
            'from src import experiment_manager as m\n'
            'original=m.VideoReader\n'
            'class SlowReader(original):\n'
            ' def __iter__(self):\n'
            '  for item in super().__iter__():\n'
            '   time.sleep(0.012)\n'
            '   yield item\n'
            'm.VideoReader=SlowReader\n'
            'if sys.argv[2]=="new":\n'
            ' m.run_experiment(video=sys.argv[3],config=sys.argv[4],output_root=sys.argv[5])\n'
            'else:\n'
            ' m.run_experiment(resume_dir=sys.argv[3])\n', encoding='utf-8')
        self.children=[]
        self.addCleanup(self._cleanup_children)

    def _cleanup_children(self):
        for child, log in self.children:
            if child.poll() is None:
                child.kill(); child.wait(timeout=10)
            log.close()

    def _spawn(self, mode, destination):
        logfile=self.work/('worker_%d.log'%len(self.children))
        log=logfile.open('w',encoding='utf-8')
        args=[sys.executable,'-B',str(self.worker),str(ROOT),mode]
        if mode=='new': args += [str(self.video),str(self.config),str(destination)]
        else: args += [str(destination)]
        child=subprocess.Popen(args,cwd=str(ROOT),stdout=log,stderr=subprocess.STDOUT)
        self.children.append((child,log))
        return child,logfile

    def _wait(self, predicate, child, logfile, timeout=30):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            value=predicate()
            if value: return value
            if child.poll() is not None:
                # 再读一次，避免在完成状态落盘与进程退出之间产生竞争。
                value=predicate()
                if value: return value
                self.fail('Worker ended early: '+logfile.read_text(encoding='utf-8',errors='replace'))
            time.sleep(.025)
        self.fail('Timed out: '+logfile.read_text(encoding='utf-8',errors='replace'))

    @staticmethod
    def _json(path):
        try: return json.loads(path.read_text(encoding='utf-8'))
        except (FileNotFoundError,json.JSONDecodeError): return {}

    def _control(self, out, action):
        tmp=out/'test_control.tmp'
        tmp.write_text(json.dumps({'action':action}),encoding='utf-8')
        os.replace(tmp,out/'control.json')

    def _complete(self, child, log):
        result=child.wait(timeout=45)
        self.assertEqual(result,0,log.read_text(encoding='utf-8',errors='replace'))

    def _compare(self, baseline, resumed):
        ref=pd.read_csv(baseline/'activity_windows.csv')
        got=pd.read_csv(resumed/'activity_windows.csv')
        columns=['window_id','start','end','duration','sample_count','expected_samples','coverage','valid',
                 'global_ratio','global_intensity','local_topk','local_max','flow_mean','flow_topk',
                 'first_sample_time','last_sample_time']
        pd.testing.assert_frame_equal(ref[columns],got[columns],check_exact=False,rtol=1e-6,atol=1e-7)
        self.assertEqual(len(got),6)
        self.assertEqual(float(got.duration.sum()),30)
        self.assertTrue(got.valid.all())
        self.assertEqual(list(got.window_id),list(range(6)))
        self.assertEqual(list(got.sample_count),[24,25,25,25,25,25])
        summary=self._json(resumed/'summary.json')
        self.assertEqual(summary['analysis_seconds'],30)
        self.assertEqual(summary['valid_seconds'],30)
        self.assertEqual(summary['runtime']['optical_flow']>0,True)
        self.assertFalse((resumed/'run.lock').exists())

    def test_pause_stop_resume_and_crash_recovery(self):
        # 基准一次完整运行，后续对逐窗口特征进行数值对比。
        base_root=self.work/'baseline'
        child,log=self._spawn('new',base_root)
        self._complete(child,log)
        baseline=next(base_root.iterdir())
        for crash in [False,True]:
            with self.subTest(crash=crash):
                output=self.work/('crash' if crash else 'stopped')
                child,log=self._spawn('new',output)
                out=self._wait(lambda: next(output.iterdir(),None) if output.exists() else None,child,log)
                self._wait(lambda: self._json(out/'progress.json').get('state')=='running',child,log)
                self._control(out,'pause')
                self._wait(lambda: self._json(out/'progress.json').get('state')=='paused',child,log)
                before=(out/'windows.jsonl').read_text(encoding='utf-8')
                time.sleep(.15)
                self.assertEqual(before,(out/'windows.jsonl').read_text(encoding='utf-8'))
                if crash:
                    child.kill(); child.wait(timeout=10)
                    self.assertTrue((out/'run.lock').exists())
                else:
                    # 从暂停恢复后在下一个提交边界安全停止。
                    self._control(out,'resume')
                    self._wait(lambda: self._json(out/'progress.json').get('state')=='running',child,log)
                    self._control(out,'stop')
                    self._complete(child,log)
                    self.assertEqual(self._json(out/'progress.json')['state'],'stopped')
                    self.assertFalse((out/'run.lock').exists())
                self.assertFalse((out/'summary.json').exists())
                rows=[json.loads(line) for line in (out/'windows.jsonl').read_text(encoding='utf-8').splitlines()]
                self.assertGreaterEqual(len(rows),1)
                self.assertLess(len(rows),6)
                # 模拟断电时最后一条日志仅写了一半；续跑只能复用完整提交。
                with (out/'windows.jsonl').open('a',encoding='utf-8') as f:
                    f.write('{"window_id":')
                resumed,resume_log=self._spawn('resume',out)
                self._complete(resumed,resume_log)
                self._compare(baseline,out)


if __name__=='__main__':
    unittest.main()
