"""Isolated scoring-side export of non-label ROI configuration only."""
from common import *
ref=json.loads(Path('../sheep_decision_v3/00_audit/runtime.json').read_text())['hashes']
src=next(V.glob('sheep_project*.json'))
assert digest(src)==ref[src.name]
roi={x['camera']:x['points'] for x in json.loads(src.read_text(encoding='utf-8-sig'))['rois']}
assert len(roi)==6
(D/'geometry.json').write_text(json.dumps(roi))
print('ROI verified',len(roi))
