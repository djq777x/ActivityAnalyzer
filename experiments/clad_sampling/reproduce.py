"""Windows entry point. Only use the two fixed Leeds archives."""
import os,sys,subprocess,zipfile,hashlib
from pathlib import Path
root=Path(os.environ.get('CLAD_ROOT','C:/CLAD_Experiment')).resolve()
data=root/'datasets/CLAD'
data.mkdir(parents=True,exist_ok=True)
def check(p,h):
    if not p.exists():return False
    sha=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):sha.update(chunk)
    return sha.hexdigest()==h
def get(url,p,h):
    if p.exists():
        if not check(p,h):raise ValueError('Checksum mismatch, existing file preserved: '+str(p))
        return
    tmp=p.with_suffix(p.suffix+'.part')
    subprocess.check_call(['curl.exe','-fLsS','--retry','3','-C','-','-o',str(tmp),url])
    if not check(tmp,h):raise ValueError('Checksum mismatch '+str(tmp))
    tmp.replace(p)
for file,h in [
    ('1/annotations','4df8e9dd3df2a6a4abe13cbce524c2322de69bf81b55dc3549fa72ff3e5edc35'),
    ('2/videos','71fdb6c614ecc4ad4afac10a55e1530cd3534011a571d3a5489897b0bd5312ce')]:
    dest=data/file.split('/')[1]
    path=dest.with_suffix('.zip')
    get('https://archive.researchdata.leeds.ac.uk/254/'+file+'.zip',path,h)
    with zipfile.ZipFile(path) as z:
        if z.testzip():raise ValueError('ZIP CRC '+file)
        for f in z.infolist():
            p=dest/f.filename
            if not p.exists():z.extract(f,dest)
            elif not f.is_dir():
                import zlib
                if zlib.crc32(p.read_bytes())!=f.CRC:raise ValueError('Existing input differs '+str(p))
h='40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
pt=next((p for p in [Path(os.environ.get('TEG_CLIP','ViT-B-32.pt')),root/'ViT-B-32.pt',Path.home()/'.cache/clip/ViT-B-32.pt'] if check(p,h)),root/'ViT-B-32.pt')
get('https://openaipublic.azureedge.net/clip/models/'+h+'/ViT-B-32.pt',pt,h)
os.environ.update(TEG_CLIP=str(pt),PYTHONUTF8='1',OMP_NUM_THREADS='2',PYTHONPATH=str(root/'modules')+os.pathsep+os.environ.get('PYTHONPATH',''))
for f in ['run.py','summarize.py']:
    subprocess.check_call([sys.executable,'-Bu',str(Path(__file__).with_name(f))])
