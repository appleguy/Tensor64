"""Independent NumPy materialization of bounded tree; CPU check, not fast path."""
import heapq
import numpy as np


def numpy_reference(trie, pieces, head, budget, heal=b''):
    width=len(pieces)
    active=[(-1., (), b'')]
    target=np.zeros(max((i for i in trie.ids if i is not None), default=-1)+1)
    unresolved=rejected=excluded=0.
    paths=[]
    while active and len(paths)<budget:
        neg,path,emitted=heapq.heappop(active); mass=-neg
        q=np.asarray(head(path),dtype=np.float64)
        if q.shape!=(width,) or not np.isfinite(q).all() or (q<0).any() or not .9998<=q.sum()<=1.0002:
            raise ValueError('invalid full head')
        q=q/q.sum(); paths.append(path)
        outputs=np.full(width,-9,dtype=np.int64)
        continuations=[]
        for i,piece in enumerate(pieces):
            if piece is None:
                outputs[i]=-3; continue
            data=emitted+piece
            if not (data.startswith(heal) or heal.startswith(data)):
                outputs[i]=-2; continue
            if len(data)<len(heal):
                outputs[i]=-1; continuations.append((i,data)); continue
            token,done=trie.longest(data[len(heal):])
            if done:
                outputs[i]=token if token is not None else -4
            else:
                outputs[i]=-1; continuations.append((i,data))
        rejected+=mass*float(q[outputs==-2].sum())
        excluded+=mass*float(q[outputs==-3].sum())
        unresolved+=mass*float(q[outputs==-4].sum())
        positive=outputs>=0
        if positive.any():
            target+=mass*np.bincount(outputs[positive],weights=q[positive],minlength=len(target))
        for i,data in continuations:
            if q[i]>0: heapq.heappush(active,(-mass*float(q[i]),path+(i,),data))
    unresolved+=sum(-a[0] for a in active)
    denom=float(target.sum())+unresolved
    if not denom: return dict(lower={},unresolved=1.,queried=paths,excluded=excluded,rejected=rejected)
    return dict(lower={int(i):float(target[i]/denom) for i in np.flatnonzero(target)},
                unresolved=unresolved/denom,queried=paths,excluded=excluded,rejected=rejected)
