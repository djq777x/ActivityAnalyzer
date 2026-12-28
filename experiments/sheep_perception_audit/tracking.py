from base import *
for v in reversed(vids()):
 if v.startswith('D01'):subprocess.run([sys.executable,'-B','-u','-X','utf8','capture.py',v,'D01_tracks'],check=True)
