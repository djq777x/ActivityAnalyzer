"""本次任务的顺序收尾；等待已启动的完整实验，不创建任何定时任务。"""
import json,time,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]; full=root/'outputs/full/20261128_213342_fd726f88';began=time.monotonic()
while True:
 p=json.loads((full/'progress.json').read_text(encoding='utf-8'))
 if p['state']=='complete':break
 if p['state'] in ['failed','stopped']:raise RuntimeError('完整实验未完成: '+p['state'])
 if time.monotonic()-began>7200:raise TimeoutError('等待完整实验超时')
 time.sleep(3)
subprocess.run([sys.executable,str(root/'tools/verify_heatmaps.py'),str(full)],check=True,cwd=root)
subprocess.run([sys.executable,str(root/'tools/build_stage_report.py')],check=True,cwd=root)
print('FINALIZATION_COMPLETE',flush=True)
