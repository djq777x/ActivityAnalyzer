import sys,json,platform,subprocess,importlib.metadata
from pathlib import Path
import psutil,yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.video_index import index_videos
from src.config import load_config
root=Path(__file__).resolve().parents[1]
info=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),logical_cpus=psutil.cpu_count(),physical_cpus=psutil.cpu_count(logical=False),ram_gb=psutil.virtual_memory().total/2**30,disk_free_gb=psutil.disk_usage(str(root)).free/2**30)
try: info['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv'],text=True)
except Exception as e: info['gpu']=str(e)
info['videos']=index_videos(r'E:\djq\JIANKONG')
info['packages']={x.metadata['Name']:x.version for x in importlib.metadata.distributions()}
(root/'environment.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'configs'/'default.yaml').write_text(yaml.safe_dump(load_config(),allow_unicode=True,sort_keys=False),encoding='utf-8')
(root/'requirements-lock.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
print(json.dumps(info,ensure_ascii=False,indent=2))
