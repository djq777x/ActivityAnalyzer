exec(open('work/run.py',encoding='utf-8-sig').read().split("m=pd.read_csv")[0])
from src.experiment_manager import run_experiment
cfg=json.loads((out/'experiment_config.json').read_text(encoding='utf8'))
completed={json.loads(p.read_text(encoding='utf8'))['video'] for p in Path('work/runs').glob('*/summary.json')}
for r in pd.read_csv(out/'september_pilot_selection.csv').itertuples():
    if r.full_path in completed:continue
    if shutil.disk_usage('C:/').free<10*2**30:raise RuntimeError('C disk low')
    run_experiment(r.full_path,cfg,str(base/'work/runs'),600)
