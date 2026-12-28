from base import *
jobs=[subprocess.Popen([sys.executable,'-B','-u','-X','utf8','capture.py',v,'other_d16']) for v in vids() if v.startswith('D16')]
assert [j.wait() for j in jobs]==[0,0]
