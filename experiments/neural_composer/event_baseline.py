"""Hold/change-aware 24 Hz symbolic music baseline.

Factorizes P(next note) into P(hold | voice, run) and
P(new note | voice, old pitch). Directly comparable in per-note NLL to
Markov2 on identical evaluation windows; transition-conditioned NLL
is reported separately so 24 Hz copy-forward is not misinterpreted as
composition quality. Rights: operates only on caller-supplied score rows.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import math
from .score import validate

ALPHA = 5.0
PITCH_ALPHA = 0.05


def fit(songs):
    change = defaultdict(lambda: [0, 0])
    voice = defaultdict(lambda: [0, 0])
    pitch = defaultdict(Counter)
    global_pitch = defaultdict(Counter)
    steps = 0
    for rows in songs:
        validate(rows)
        for v in range(4):
            run = 1
            for t in range(1, len(rows)):
                old, new = rows[t-1][v], rows[t][v]
                k = (v, min(run,24))
                outcome = int(new != old)
                change[k][outcome] += 1
                voice[v][outcome] += 1
                if outcome:
                    pitch[(v,old)][new] += 1
                    global_pitch[v][new] += 1
                    run = 1
                else:
                    run += 1
                steps += 1
    if not steps:
        raise ValueError("empty training corpus")
    return {"change": dict(change), "voice":dict(voice),
            "pitch":dict(pitch), "global_pitch":dict(global_pitch),
            "steps":steps}


def _change_prob(m,v,run):
    base=m["voice"][v]
    prior=(base[1]+1)/(sum(base)+2)
    key=(v,min(run,24))
    h,c=m["change"].get(key, (0,0))
    return (c+ALPHA*prior)/(h+c+ALPHA)


def _pitch_prob(m,v,old,target):
    counts=m["pitch"].get((v,old),Counter())
    general=m["global_pitch"].get(v,Counter())
    # Continuous backoff with nonzero support over all other notes.
    probs={}
    total=sum(general.get(n,0) for n in range(128) if n!=old)
    for n in range(128):
        if n==old: continue
        prior=(general.get(n,0)+PITCH_ALPHA)/(total+127*PITCH_ALPHA)
        probs[n]=(counts.get(n,0)+ALPHA*prior)/(sum(counts.values())+ALPHA)
    return probs.get(target,0.0), probs


def evaluate(m,rows):
    validate(rows)
    logp=0.0
    change_logp=0.0
    pitch_logp=0.0
    transition_count=0
    accurate=0
    total=0
    for v in range(4):
        run=1
        for t in range(2,len(rows)):
            old,new=rows[t-1][v],rows[t][v]
            pchange=_change_prob(m,v,run)
            pnew,pitch_probs=_pitch_prob(m,v,old,new)
            changed=old!=new
            if changed:
                prob=pchange*pnew
                change_logp+=math.log(pchange)
                pitch_logp+=math.log(pnew)
                transition_count+=1
            else:
                prob=1-pchange
                change_logp+=math.log(1-pchange)
            logp+=math.log(prob)
            best=max(pitch_probs,key=lambda n:pitch_probs[n])
            predicted=best if pchange*pitch_probs[best]>1-pchange else old
            accurate+=predicted==new
            total+=1
            run=1 if changed else run+1
    return {"tokens":total,"nll_nats":-logp/total,
            "perplexity":math.exp(-logp/total),
            "top1_accuracy":accurate/total,
            "transition_count":transition_count,
            "transition_fraction":transition_count/total,
            "change_nll_nats":-change_logp/total,
            "pitch_nll_given_change":(-pitch_logp/transition_count
                                      if transition_count else None)}


def evaluate_windows(m,windows):
    stats=[evaluate(m,rows) for _,rows in windows]
    n=sum(s["tokens"] for s in stats)
    t=sum(s["transition_count"] for s in stats)
    nll=sum(s["nll_nats"]*s["tokens"] for s in stats)/n
    return {
        "tokens":n, "transition_count":t, "transition_fraction":t/n,
        "nll_nats":nll, "perplexity":math.exp(nll),
        "top1_accuracy":sum(s["top1_accuracy"]*s["tokens"] for s in stats)/n,
        "change_nll_nats":sum(s["change_nll_nats"]*s["tokens"] for s in stats)/n,
        "pitch_nll_given_change":(
            sum(s["pitch_nll_given_change"]*s["transition_count"]
                for s in stats if s["transition_count"])/t if t else None),
    }


def sample(m,context,*,steps=384,seed=1996):
    from .score import validate
    import random
    validate(context)
    if not 1<=steps<=24000:
        raise ValueError("invalid length")
    rng=random.Random(seed)
    history=[tuple(r) for r in context]
    for _ in range(steps):
        row=[]
        for v in range(4):
            old=history[-1][v]
            run=1
            for earlier in reversed(history[:-1]):
                if earlier[v]!=old:break
                run+=1
                if run>=24:break
            if rng.random()>=_change_prob(m,v,run):
                row.append(old)
            else:
                _,prob=_pitch_prob(m,v,old,0)
                pitches=sorted(prob)
                row.append(rng.choices(pitches,weights=[prob[x] for x in pitches],k=1)[0])
        history.append(tuple(row))
    return history[-steps:]
