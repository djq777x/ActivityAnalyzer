"""Explicit local-only export with independent replay of the evaluation checks."""
from pathlib import Path
import re,subprocess,sys,zipfile,tempfile,hashlib
D=Path(__file__).resolve().parent
files=[D/n for n in 'README.md Sheep15_正式实验报告.md requirements.txt resume.ps1 continue_run.py extract.py recover.py global_activity.py local_activity.py math_sampling.py masked.py motion.json prompts.json v2.json choose.py evaluate.py validate.py tables.py diagnose.py check_models.py package_results.py'.split()]
files+=[D/'results'/n for n in 'ablation.csv boundary_events.csv by_camera.csv by_class.csv camera_class.csv cases.csv cheap_scores.csv config.json coverage.png decisions.csv efficiency.csv event_coverage.csv failed_windows.csv folds.csv frozen.json intact_videos_sensitivity.csv models.txt mounting.csv mounting.png online.csv per_video.csv per_video_task.csv plans.csv replay.csv runtime.csv sampling.csv selection_changes.csv swaps.csv unscorable.csv window_check.csv'.split()]
p=D/'Sheep15_Laptop_results.zip'
with zipfile.ZipFile(p.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
 for f in files:
  b=f.read_bytes()
  if f.suffix!='.png':
   s=b.decode('utf-8-sig')
   if re.search(r'(?i)(?:\b[A-Z]:[\\/]|/(?:Users|home|root)/|\\(?:Users)\\|BEGIN (?:OPENSSH|RSA) PRIVATE KEY|gh[pousr]_[a-zA-Z0-9]{20,})',s):raise ValueError(f)
  z.writestr(f.relative_to(D).as_posix(),b)
with zipfile.ZipFile(p.with_suffix('.tmp')) as z,tempfile.TemporaryDirectory(dir=D) as folder:
 assert z.testzip() is None and len(z.namelist())==len(files)
 z.extractall(folder)
 subprocess.run([sys.executable,'-B','validate.py'],cwd=folder,check=True)
p.with_suffix('.tmp').replace(p)
print(len(files),p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest())


