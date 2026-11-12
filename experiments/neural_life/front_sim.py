import numpy as np
N=129
def run(mode,steps=40,seed=1):
    r=np.random.default_rng(seed)
    p=np.zeros((N,N),np.uint8); c=N//2; p[c,c]=1  # one cell ahead of 0
    for _ in range(steps):
        a=(p+1)&15
        def sh(dy,dx): return np.roll(np.roll(p,dy,0),dx,1)
        m=sum((sh(dy,dx)==a) for dy,dx in [(-1,0),(1,0),(0,-1),(0,1)]).astype(int)
        d=sum((sh(dy,dx)==a) for dy,dx in [(-1,-1),(-1,1),(1,-1),(1,1)]).astype(int)
        if mode=="moore": go=(m+d)>0
        else: go=(m>0)|((d>0)&(r.random((N,N))<0.5))
        p=np.where(go,a,p)
    return p
for mode in("moore","gated"):
    p=run(mode); c=N//2; act=(p!=0)
    ys,xs=np.nonzero(act); rr=np.hypot(ys-c,xs-c); th=np.arctan2(ys-c,xs-c)
    ax=rr[(abs(np.sin(2*th))<.1)].max(); dg=rr[(abs(np.sin(2*th))>.95)].max()
    print(mode,"axis r",round(ax,1),"diag r",round(dg,1),"ratio",round(dg/ax,3))
