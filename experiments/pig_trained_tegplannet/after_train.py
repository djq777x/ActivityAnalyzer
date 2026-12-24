from pathlib import Path
import time,sys,subprocess
home=Path(__file__).resolve().parent
for _ in range(720):
    if (home/'formal.json').exists():break
    time.sleep(5)
else:raise TimeoutError('Training not finished')
for step,cmd in [('trained',''),('validation','validate.py val'),('test','validate.py test'),('comparison','replay_pig.py'),('on_demand','online_pig.py'),('figures','summarize.py')]:
    if cmd:
        with open('local/'+step+'.log','w') as f:
            name,*args=cmd.split()
            subprocess.run([sys.executable,'-u',str(home/name),*args],stdout=f,stderr=subprocess.STDOUT,check=True)
    subprocess.run(['git','add','--',home.relative_to(Path.cwd())],check=True)
    subprocess.run(['git','commit','-m','Record pig '+step+' stage'],check=True)
    print(step,flush=True)
