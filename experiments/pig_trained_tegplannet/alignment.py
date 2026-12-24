"""Diagnostic only. No frame shifts, removal or label correction."""
from prepare import *
def audit():
    rows=[]
    for r in csv_rows(out/'split.csv'):
        p=root/r['date_folder']/r['clip']
        grid,_=ground_grid(p/'output.json')
        video=cv2.VideoCapture(str(p/'color.mp4'))
        masks=[];diff=[];prev=None
        for i in range(1800):
            assert video.grab()
            if i%3:continue
            ok,im=video.retrieve();assert ok
            gray=cv2.cvtColor(cv2.resize(im,(160,90),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
            mask=np.zeros(gray.shape,np.uint8)
            for _,_,b in grid[i//3]:
                x,y,u,v=np.rint(np.array(b)/8).astype(int)
                mask[y:v,x:u]=1
            if i and i%3==0:
                d=gray.astype(float)-prev
                diff.append(abs(d-np.median(d))>20)
            prev=gray;masks.append(mask)
        video.release()
        motion=np.array(diff)
        cover=np.maximum(masks[1:],masks[:-1])
        def score(d):
            return np.sum(motion*np.roll(cover,d,axis=0))/motion.sum()
        rows.append(dict(video=p.name,split=r['split'],raw_sha=r['color_sha256'],area=cover.mean(),aligned=score(0),shift30sec=score(60),shift60sec=score(120),shift120sec=score(240)))
        print(p.name,rows[-1]['aligned'],rows[-1]['shift60sec'])
    write(out/'alignment.csv',rows)
if __name__=='__main__':audit()
