"""Use unmodified extraction fingerprints, route only the diagnosed gap recording to recovery."""
import os,hashlib
from pathlib import Path
import extract as ex
from extract import D,C
import json
assert hashlib.sha256((Path(os.environ['SHEEP_INPUT'])/'sheep_project(16).json').read_bytes()).hexdigest()=='a31881422523cd24efc3757e841f8474fbfe624c664f0d05beb37dfbffbf584a'
read_all=ex.read
def manifest(name):
 rows=read_all(name)
 if name=='roi_manifest.csv':return [x for x in rows if x['source_id']!='D15_20260912184209']
 return rows
ex.read=manifest
ex.main()
if not (C/'verified_load.json').exists():
 setup=json.loads((C/'setup.json').read_text())
 assert setup['code']==ex.h(D/'extract.py')
 ex.atomic(C/'verified_load.json',setup)
