from run import *
def tests():
    assert label('pours teapot')=='pouring' and label('adds sugar')=='other'
    assert label('eats cereal')=='eating' and label('drinks from mug')=='drinking'
    g=pd.DataFrame([('a',1,4),('a',2,5),('b',2,6)],columns=['rater','start','end'])
    chunks,j,n=consensus(g,['a','b','c'])
    assert n==3 and abs(j-.2)<1e-9 and [(a,b) for a,b,k in chunks if k>=2]==[(2,5)]
    assert metrics([0,1],[(3,7)])['covered']==1
    assert metrics([0],[(5,10)])['hit']==0
    assert metrics([0],[])['negative_s']==5
    assert metrics([0],[(4,14)])['h10']==1
    assert metrics([0],[(4,14)])['h30']==0
    assert metrics([],[(1,3)])['hit']==0
    for n in [1,4,19,20,21,35,48,120]:
        for b in B:
            k=int(n*b)
            for m in METHODS:
                ids=choose(m,k,np.zeros(n),np.zeros(n),42)
                assert len(set(ids))==len(ids)==k and all(0<=i<n for i in ids)
                if m in ('E5','E6'):assert ids[:k//2]==uniform(n,k//2)
    print('CPU checks passed')
if __name__=='__main__':tests()
