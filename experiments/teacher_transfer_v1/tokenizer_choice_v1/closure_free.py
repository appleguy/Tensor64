#!/usr/bin/env python3
"""Held-out teacher-boundary-refining vocabulary comparison."""
import bisect, hashlib, json, random
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
from choice import build, byte_alphabet, CONTROLS
from teacher_fit import P, D, PATHS, INV

BASE = set(byte_alphabet().values())
def fit(path, texts):
    doc = json.loads(path.read_text()); teacher = Tokenizer.from_file(str(path)); teacher.encode_special_tokens = True
    specials = {x['content'] for x in doc['added_tokens']}
    freq = Counter(t for s in texts for t in teacher.encode(s, add_special_tokens=False).tokens if t not in specials)
    def ascii_piece(t):
        return all(c in INV and (INV[c] in (9,10,13) or 32 <= INV[c] <= 126) for c in t)
    candidates = [t for t in doc['model']['vocab'] if t not in BASE and t not in specials and ascii_piece(t)]
    candidates.sort(key=lambda t: (-freq[t], doc['model']['vocab'][t]))
    selected = BASE | set(candidates[:16384-len(CONTROLS)-len(BASE)])
    if len(selected) != 16384-len(CONTROLS): raise ValueError('insufficient vocabulary')
    return selected, sum(freq[t] == 0 for t in selected-BASE)

def segment(token, vocab, maxlen):
    # DP over positions; count candidate substring iterations.
    n=len(token); dp=[0]+[n+1]*n; prev=[0]*(n+1); probes=0

    for end in range(1,n+1):
        for start in range(max(0,end-maxlen),end):
            probes+=1
            if dp[start]+1 < dp[end] and token[start:end] in vocab:
                dp[end]=dp[start]+1; prev[end]=start
    out=[]; pos=n
    while pos:
        start=prev[pos]; out.append(token[start:pos]); pos=start
    return out[::-1],probes

def raw(tokens, text):
    pieces=[bytes(INV[c] for c in t) for t in tokens]
    if b''.join(pieces)!=text.encode(): raise ValueError('tokenizer altered text')
    return pieces

def main():
    corpus=D/'common_train.jsonl'; kept=P/'tokenizer_control_v1/ce-kept-v2/kept.jsonl'
    rows=[(x['text'],'a:'+str(x['fineweb_row'])) for l in corpus.open() if (x:=json.loads(l))['text'].isascii()]
    rows += [(x['messages'][-1]['content'],'b:'+x['unit']) for l in kept.open() if (x:=json.loads(l))]
    assert len(rows)==2846
    # Hash group identifiers, ensuring any identical text also stays together.
    parent=list(range(len(rows))); seen={}
    def root(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for i,(text,group) in enumerate(rows):
        for key in (('group',group),('text',text)):
            if key in seen: parent[root(i)]=root(seen[key])
            else: seen[key]=i
    groups={}
    for i in range(len(rows)): groups.setdefault(root(i),[]).append(i)
    rng=random.Random(42); gs=list(groups.values()); rng.shuffle(gs)
    test={i for g in gs[:len(gs)//5] for i in g}; train=[s for i,(s,_) in enumerate(rows) if i not in test]; held_indices=sorted(test); held=[rows[i][0] for i in held_indices]; held_groups=[root(i) for i in held_indices]
    print('split',len(train),len(held),flush=True)
    for name in ('Nemotron','LFM2.5'):
        path=PATHS[name]; vocab,unused=fit(path,train); stats={}; doc=build(path,train,16384,stats)
        teacher=Tokenizer.from_file(str(path)); teacher.encode_special_tokens=True
        student=Tokenizer.from_str(json.dumps(doc,ensure_ascii=False)); student.encode_special_tokens=True
        maxlen=max(map(len,vocab)); records=[]
        for text in held:
            ts=teacher.encode(text,add_special_tokens=False).tokens; tr=raw(ts,text)
            ss=student.encode(text,add_special_tokens=False).tokens; sr=raw(ss,text)
            te=[]; n=0
            for p in tr: n+=len(p); te.append(n)
            se=[]; n=0
            for p in sr: n+=len(p); se.append(n)
            starts={0,*te[:-1]}; ends=set(te)
            single=sum(a in starts and b in ends and bisect.bisect_right(te,a)==bisect.bisect_left(te,b) for a,b in zip([0,*se[:-1]],se))
            exact=sum(a in starts and b<=te[bisect.bisect_right(te,a)] for a,b in zip([0,*se[:-1]],se))
            count=probes=ones=0
            for t in ts:
                parts,ops=segment(t,vocab,maxlen); count+=len(parts); probes+=ops; ones+=len(parts)==1
            boundaries={0,*se}
            exact_teacher=sum(a in boundaries and b in boundaries for a,b in zip([0,*te[:-1]],te))
            records.append((len(text.encode()),len(te),len(se),single,exact,count,ones,probes,exact_teacher))
        totals=[sum(r[i] for r in records) for i in range(9)]
        diffs=[]; rng=random.Random(42)
        clusters={}
        for g,r in zip(held_groups,records): clusters.setdefault(g,[]).append(r)
        clusters=list(clusters.values())
        for _ in range(2000):
            sample=[r for _ in clusters for r in clusters[rng.randrange(len(clusters))]]; z=[sum(r[i] for r in sample) for i in range(9)]
            diffs.append((z[0]/z[5]-z[0]/z[2], z[6]/z[1]-z[3]/z[1]))
        cis=[[sorted(x[j] for x in diffs)[k] for k in (50,1949)] for j in (0,1)]
        print(name,'totals',totals,'unused',stats['unobserved_pieces'],unused,'CI delta bpt,one',cis,flush=True)
if __name__=='__main__': main()
