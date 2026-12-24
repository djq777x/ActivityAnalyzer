from common import *
import cv2,os,time,yaml
root=Path(os.environ['EDINBURGH']) if 'EDINBURGH' in os.environ else Path.cwd().parents[0]/'download/annotated/annotated'
local=Path('local').resolve()
out=Path(__file__).resolve().parent
targets=['eat','standing','walk','lying']
def prepare():
    start=time.time()
    rows=[]; stats=[]; data={}
    for f in sorted(root.glob('*/*/output.json')):
        p=f.parent
        sess,num=json.loads(f.read_text())['fullVideoFilePath'].removesuffix('color.mp4').rstrip('/').split('/')[-2:]
        assert num.startswith(p.name)
        split={'2019-11-05':'val','2019-12-02':'test'}.get(sess[:10],'train')
        t=capture_times(p);grid,n=ground_grid(f)
        assert n==8 and all(len(g)==8 for g in grid)
        data[p]=(split,t,grid)
        rows.append(dict(date_folder=p.parent.name,clip=p.name,session=sess,split=split,seconds=t[-1],ids=n,color_sha256=sha(p/'color.mp4'),json_sha256=sha(f),times_sha256=sha(p/'times.txt')))
    assert Counter(x['split'] for x in rows)==dict(train=8,val=2,test=2) and len(set(x['color_sha256'] for x in rows))==12
    names=targets+sorted({b for _,_,g in data.values() for z in g for _,b,_ in z}-set(targets))
    for p,(split,t,grid) in data.items():
        folder=local/'data'
        for d in ['images','labels']:(folder/d/split).mkdir(parents=True,exist_ok=True)
        cap=cv2.VideoCapture(str(p/'color.mp4'));counts=Counter();full=Counter();clipped=0
        for k in range(1800):
            assert cap.grab()
            if k%3: continue
            z=grid[k//3];full.update(b for _,b,_ in z)
            if split=='train' and k%6: continue
            ok,img=cap.retrieve();assert ok and img.shape[:2]==(720,1280)
            key=f'{p.parent.name}_{p.name}_{k:04d}'
            assert cv2.imwrite(str(folder/'images'/split/(key+'.jpg')),cv2.resize(img,(640,360),interpolation=cv2.INTER_AREA),[1,94])
            lines=[]
            for ident,b,box0 in z:
                a=np.array(box0)/[1280,720,1280,720];x,y,u,v=a.clip(0,1)
                clipped+=int(np.any((a<0)|(a>1)))
                assert u>x and v>y
                lines.append(f'{names.index(b)} {(u+x)/2:.8f} {(v+y)/2:.8f} {u-x:.8f} {v-y:.8f}')
                counts[b]+=1
                if k==0:
                    cv2.rectangle(img,(int(1280*x),int(720*y)),(int(1280*u),int(720*v)),(0,210,255),2)
                    cv2.putText(img,b,(int(x*1280),max(20,int(y*720))),0,.65,(0,255,0),2)
            if k==0:cv2.imwrite(str(local/(key+'.jpg')),img)
            (folder/'labels'/split/(key+'.txt')).write_text('\n'.join(lines)+'\n')
        assert not cap.grab();cap.release()
        for b in names:stats.append(dict(split=split,video=p.name,label=b,grid_instances=full[b],exported=counts[b]))
        print(split,p,counts,clipped,flush=True)
    write(out/'split.csv',rows);write(out/'instances.csv',stats)
    (local/'pig.yaml').write_text(yaml.safe_dump(dict(path=folder.as_posix(),train='images/train',val='images/val',test='images/test',names=names)))
    print('seconds',time.time()-start)
if __name__=='__main__':prepare()
