from base import *
for v in vids():
 if v.startswith('D16'):subprocess.run([sys.executable,'-B','-u','-X','utf8','capture.py',v,'missing_lying'],check=True)
