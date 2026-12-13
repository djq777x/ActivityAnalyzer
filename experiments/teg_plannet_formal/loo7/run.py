"""End-to-end development CLI. Never uses the independent test partition."""
import os,sys,subprocess
from pathlib import Path
from argparse import ArgumentParser
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
out=Path(__file__).resolve().parent
p=ArgumentParser()
p.add_argument('--refresh',action='store_true',help='Validate source data and prepare missing development caches')
p.add_argument('--n',type=int,default=7)
p.add_argument('--audit-only',action='store_true')
p.add_argument('--output-name',help='Separate sibling directory for new cohort or rerun')
args=p.parse_args()
if args.output_name:
    import shutil,re
    if not re.fullmatch(r'loo_[A-Za-z0-9_-]+',args.output_name):p.error('Use loo_ followed by a cohort ID')
    dest=out.parent/args.output_name
    dest.mkdir(exist_ok=True)
    for src in [*out.glob('*.py'),out/'.gitignore']:
        target=dest/src.name
        if target.exists():
            if target.read_bytes()!=src.read_bytes():p.error('Output has different code')
        else:shutil.copyfile(src,target)
    out=dest
elif args.n!=7 and out.name=='loo7':p.error('Use --output-name loo_cohortID to preserve published results')
def run(file,*flags):subprocess.run([sys.executable,'-B',str(out/file),*flags],check=True)
if args.audit_only:run('summarize_loo.py')
else:run('loo.py','--n',str(args.n),*(['--refresh'] if args.refresh else []))
run('verify.py')
run('cases.py')
