"""Small neural event-conditional sequence model, CPU-only research harness.

P(next | current) = P(HOLD) or P(CHANGE)*P(new pitch | CHANGE).
The old pitch is excluded from the changed-pitch categorical support.
Reports both held-out overall NLL and conditional changed-pitch NLL.
"""
from __future__ import annotations
import math
import random


def torch_lib():
    import torch
    from torch import nn
    return torch,nn


def run_features(rows):
    """Voice run length through each input frame, capped at 24."""
    runs=[]
    previous=None
    accum=[0]*4
    for row in rows:
        for v in range(4):
            accum[v] = min(24,accum[v]+1) if previous and row[v]==previous[v] else 1
        runs.append(tuple(accum))
        previous=row
    return runs


def build(hidden=64,embed=16):
    torch,nn=torch_lib()
    if hidden not in (64,128) or embed!=16:
        raise ValueError("unsupported event shape")
    class EventGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.pitch_embedding=nn.ModuleList([nn.Embedding(128,embed) for _ in range(4)])
            self.run_embedding=nn.ModuleList([nn.Embedding(25,4) for _ in range(4)])
            self.gru=nn.GRU((embed+4)*4,hidden,num_layers=2,batch_first=True)
            self.change=nn.Linear(hidden,4)
            self.pitch=nn.Linear(hidden,4*128)
        def forward(self, x,run):
            inp=torch.cat(
                [torch.cat([self.pitch_embedding[v](x[:,:,v]),
                            self.run_embedding[v](run[:,:,v])],dim=-1)
                 for v in range(4)],dim=-1)
            h,_=self.gru(inp)
            return self.change(h),self.pitch(h).reshape(*h.shape[:2],4,128)
    return EventGRU()


def make_batch(items,sequence,batch_size,rng):
    torch,_=torch_lib()
    candidates=[rows for _,rows in items if len(rows)>=sequence+1]
    if not candidates:
        raise ValueError("all songs shorter than window")
    frames=[]
    for _ in range(batch_size):
        rows=rng.choice(candidates)
        start=rng.randrange(len(rows)-sequence)
        frames.append(rows[start:start+sequence+1])
    x=torch.tensor([s[:-1] for s in frames],dtype=torch.long)
    y=torch.tensor([s[1:] for s in frames],dtype=torch.long)
    run=torch.tensor([run_features(s[:-1]) for s in frames],dtype=torch.long)
    return x,run,y


def scores(change_logits,pitch_logits,x,y,*,discard_first=False):
    torch,nn=torch_lib()
    changed=(x!=y)
    pitch_logits=pitch_logits.scatter(3,x.unsqueeze(-1),-1.0e9)
    changed_nll=nn.functional.binary_cross_entropy_with_logits(
        change_logits,changed.float(),reduction="none")
    logprob=nn.functional.log_softmax(pitch_logits,dim=-1)
    pitch_nll=-logprob.gather(3,y.unsqueeze(-1)).squeeze(-1)
    pitch_nll=torch.where(changed,pitch_nll,torch.zeros_like(pitch_nll))
    if discard_first:
        changed=changed[:,1:]
        changed_nll=changed_nll[:,1:]
        pitch_nll=pitch_nll[:,1:]
        change_logits=change_logits[:,1:]
        pitch_logits=pitch_logits[:,1:]
        x=x[:,1:]
        y=y[:,1:]
    total=changed_nll+pitch_nll
    probs=torch.softmax(pitch_logits,dim=-1)
    pchange=torch.sigmoid(change_logits)
    best=probs.argmax(-1)
    pbest=probs.max(-1).values*pchange
    prediction=torch.where(pbest>(1-pchange),best,x)
    return {
        "loss":total.mean(),
        "nll_sum":total.sum().detach(),
        "change_nll_sum":changed_nll.sum().detach(),
        "pitch_nll_sum":pitch_nll.sum().detach(),
        "changed":int(changed.sum()),
        "correct":int((prediction==y).sum()),
        "tokens":y.numel()
    }


def evaluate(net, windows):
    torch,_=torch_lib()
    totals=dict(nll_sum=0.0,change_nll_sum=0.0,pitch_nll_sum=0.0,
                changed=0,correct=0,tokens=0)
    net.eval()
    with torch.no_grad():
        for _,rows in windows:
            x=torch.tensor([rows[:-1]],dtype=torch.long)
            y=torch.tensor([rows[1:]],dtype=torch.long)
            run=torch.tensor([run_features(rows[:-1])],dtype=torch.long)
            ch,pitch=net(x,run)
            r=scores(ch,pitch,x,y,discard_first=True)
            for k in totals:
                totals[k]+=float(r[k]) if k.endswith("_sum") else int(r[k])
    n=totals["tokens"]
    t=totals["changed"]
    nll=totals["nll_sum"]/n
    return {
        "tokens":n, "transition_count":t, "transition_fraction":t/n,
        "nll_nats":nll, "perplexity":math.exp(nll),
        "top1_accuracy":totals["correct"]/n,
        "change_nll_nats":totals["change_nll_sum"]/n,
        "pitch_nll_given_change":totals["pitch_nll_sum"]/t if t else None
    }


def train(items,windows,*,hidden=64,steps=100,sequence=48,batch_size=4,seed=1996,lr=0.001):
    torch,nn=torch_lib()
    if not 1<=steps<=100000 or not 1<=batch_size<=64:
        raise ValueError("training limits")
    torch.manual_seed(seed)
    torch.set_num_threads(min(2,torch.get_num_threads()))
    random_state=random.Random(seed)
    net=build(hidden)
    opt=torch.optim.AdamW(net.parameters(),lr=lr)
    for _ in range(steps):
        net.train()
        x,run,y=make_batch(items,sequence,batch_size,random_state)
        ch,p=net(x,run)
        loss=scores(ch,p,x,y)["loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.0)
        opt.step()
    metrics=evaluate(net,windows)
    metrics.update({"parameters":sum(p.numel() for p in net.parameters()),
                    "training_steps":steps,
                    "last_train_nll":float(loss.detach())})
    return net,metrics


def generate(net,context,*,steps=384,seed=1996,temperature=1.0):
    """Fixed-seed generated continuation, 4 voices in T64S row order.

    Rebuilds bounded 96-step recurrent context per generated frame; this is
    deliberately host-side audition code and NOT the N64 runtime schedule.
    """
    from .score import validate
    torch,_=torch_lib()
    validate(context)
    if not 1<=steps<=24000 or not 0.2<=temperature<=3.0:
        raise ValueError("invalid generation arguments")
    rng=torch.Generator(device="cpu")
    rng.manual_seed(seed)
    history=[tuple(r) for r in context]
    net.eval()
    with torch.no_grad():
        for _ in range(steps):
            window=history[-96:]
            x=torch.tensor([window],dtype=torch.long)
            runs=torch.tensor([run_features(window)],dtype=torch.long)
            ch,logits=net(x,runs)
            probs=torch.sigmoid(ch[0,-1]/temperature)
            logits=logits[0,-1].clone()
            prev=x[0,-1]
            logits.scatter_(1,prev[:,None],-1.0e9)
            choice=torch.softmax(logits/temperature,dim=-1)
            next_pitch=[]
            for v in range(4):
                change=bool(torch.rand((),generator=rng)<probs[v])
                if change:
                    new=int(torch.multinomial(choice[v],1,generator=rng).item())
                else:
                    new=int(prev[v])
                next_pitch.append(new)
            history.append(tuple(next_pitch))
    return history[-steps:]
