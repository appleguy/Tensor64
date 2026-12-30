"""Reference: replay per set, split by row intersections, compare all actor pairs."""
from collections import defaultdict,Counter
from itertools import combinations


def check(g,access,expected,*,initial=None,final=None):
    tags,open_rows=({}, {}) if initial is None else (initial[0].copy(), initial[1].copy())
    bins=defaultdict(list)
    # Each set can only hold its last allocation or be empty. Keep this
    # overestimate even after invalidation. The set replay decides hits.
    allocated={slot: tag*g.d_line for (kind,slot),(tag,_) in tags.items() if kind=="D"}
    traffic=[]
    totals=Counter()
    for index,a in enumerate(sorted(access,key=lambda x:x.begin)):
        if a.op in ("PI","SP"):
            traffic.append((a,a.op,a.address,a.size))
        elif a.op=="index":
            totals["D_index_lines"] += g.d_sets
            for i in range(g.d_sets):
                bins["D",i].append((None,a))
        else:
            k,w,n=("I",g.i_line,g.i_sets) if a.op=="I" else ("D",g.d_line,g.d_sets)
            addr=a.address-a.address%w
            end=a.address+a.size
            if a.op in ("flush","invalidate","wb"):
                totals["D_"+a.op+"_lines"] += (end-addr+w-1)//w
                if end-addr>n*w:
                    for slot,last in allocated.items():
                        if addr<=last<end:
                            bins["D",slot].append((last,a))
                    continue
            while addr<end:
                slot=(addr//w)%n
                if a.op in ("R","W"):
                    allocated[slot]=addr
                bins[k,slot].append((addr,a))
                addr+=w
    for (kind,slot),log in bins.items():
        tag,dirty=tags.pop((kind,slot),(None,False))
        live=None if tag is None else tag*(g.i_line if kind=="I" else g.d_line)
        for addr,a in log:
            if a.op in ("invalidate","wb","flush","index"):
                if a.op!="index" and addr!=live:
                    continue
                if dirty:
                    if a.op=="invalidate":
                        raise ValueError("invalid dirty discard")
                    totals["writeback"]+=1
                    traffic.append((a,"CPU",live,g.d_line))
                dirty=False
                if a.op!="wb":
                    live=None
            elif live==addr:
                totals[kind+"_hit"]+=1
                dirty|=a.op=="W"
            else:
                if live is not None:
                    totals[kind+"_replace"]+=1
                if dirty:
                    totals["writeback"]+=1
                    traffic.append((a,"CPU",live,g.d_line))
                live,dirty=addr,a.op=="W"
                totals[kind+"_miss"]+=1
                traffic.append((a,"CPU",addr,g.i_line if kind=="I" else g.d_line))
        if live is not None:
            tags[kind,slot]=(live//(g.i_line if kind=="I" else g.d_line),dirty)
    totals["dirty_end"]=sum(dirty for _,dirty in tags.values())
    streams=defaultdict(list)
    for a,actor,addr,size in traffic:
        first=addr-g.base
        last=first+size
        for page in range(first//g.row,1+(last-1)//g.row):
            lo=max(first,page*g.row)
            hi=min(last,(page+1)*g.row)
            def t(x):
                return a.begin+(x-first)*(a.end-a.begin)//size
            streams[actor].append((t(lo),t(hi),lo//g.bank_bytes,page))
            totals[actor+"_rows"]+=1
    # Reconstruct each bank independently. Equal starts sort by end then actor.
    # This is a replay assumption, not measured arbiter order.
    grouped=defaultdict(list)
    for actor,events in streams.items():
        for start,stop,b,page in events:
            grouped[b].append((start,stop,actor,page))
    for bank,events in grouped.items():
        pages=[e[3] for e in sorted(events)]
        prior=open_rows.get(bank)
        if prior is not None and pages[0]%(g.bank_bytes//g.row)!=prior:
            totals["row_change"]+=1
        open_rows[bank]=pages[-1]%(g.bank_bytes//g.row)
        for a,b in zip(pages,pages[1:]):
            if a!=b:
                totals["row_change"]+=1
    for x,y in combinations(sorted(streams),2):
        ylist=sorted(streams[y])
        i=0
        for start,end,b,p in sorted(streams[x]):
            while i<len(ylist) and ylist[i][1]<=start:
                i+=1
            for j in range(i,len(ylist)):
                s,e,c,q=ylist[j]
                if s>=end:
                    break
                length=min(end,e)-max(start,s)
                if length>0:
                    key=x+"_"+y
                    totals[key+"_overlap"]+=length
                    if b==c:
                        totals[key+("_same" if p==q else "_conflict")]+=length
    if final is not None and final!=(tags,open_rows):
        raise ValueError("terminal cache or row state disagrees with reference")
    if dict(totals)!=expected:
        raise ValueError("reference replay disagreement "+str((dict(totals),expected)))
    return dict(totals)

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
