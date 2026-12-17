"""Check executable, noncontiguous cartridge image, session and decoder oracle."""
import hashlib
import json
from pathlib import Path
import sys
from zlib import crc32

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"l1_boot_probe"))
from score_boot import require, _read_screen
if __package__:
    from .page_heads import convert
else:
    from page_heads import convert


def sha(value):
    return hashlib.sha256(value).hexdigest()


def expected_writes(header, count, *, story=False, split=False):
    """SCREEN, START, ARENA, COLD, optional cold E, then T/P[/S][/A][/E][/C1], DONE."""
    info = header.strip().split(b",")[1:]
    require(8 <= len(info) <= 16 and info[0] == b"START" and
            all(x in (b"0", b"1") for x in info[8:]), "mail header")
    edge = len(info) >= 11 and info[10] == b"1"
    stride = 2 + int(story) + int(len(info) >= 10 and info[9] == b"1") + int(edge) + int(split)
    return 5 + int(edge) + count * stride + {12:16, 13:48, 14:64, 15:64, 16:64}.get(len(info),0)


def _finished_screen(folder, writes):
    # A failing guest reports its first uncommitted position, then parks.
    # It may never draw the requested frame. Preserve the failure in that case.
    terminal = writes[-1].strip() if writes else b""
    if terminal.startswith(b"LDEC,DONE,1,0,"):
        last = next((r for r in reversed(writes)
                     if r.startswith((b"LDEC,FAULT,", b"LDEC,MISMATCH,", b"LDEC,T,"))), b"")
        detail = (terminal[:64] + b" " + last.strip()[:192]).decode("ascii", "replace")
        raise ValueError(f"guest rejected decode at first uncommitted position ({detail})")
    require(len(writes) >= 5 and terminal.startswith(b"LDEC,DONE,1,1,"),
            "terminal mailbox")
    images = list(folder.glob("screenshot-*.png"))
    require(len(images) == 1, f"expected one terminal screenshot, found {len(images)}")
    return images[0]


PROFILE_TAG=b"LDEC,C1,%u,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu\n"
PROFILE_FIELDS=("norm","residual","router","activation","quantize","stripes",
                "prepare","rope","append","sample")


def split_profile(row, i, elapsed, pi, sp, att):
    """C1 windows are disjoint except that stripes contains SP and prepare."""
    require(len(row)==2+len(PROFILE_FIELDS) and row[:2]==["C1",str(i)],"split timing order")
    require(all(x.isascii() and x.isdigit() and len(x)<=10 for x in row[2:]),"split timing code")
    c=dict(zip(PROFILE_FIELDS,map(int,row[2:])))
    require(all(0<x<elapsed for x in c.values()),"split timing range")
    require(c["stripes"]>=sp+c["prepare"],"nested launch time")
    require(sum(c.values())-c["prepare"]+pi+att<=elapsed,"non-overlap time")
    return c


def media_check(rom, manifest, readback=None):
    body = Path(rom).read_bytes()
    raw = Path(manifest).read_bytes()
    d = json.loads(raw)
    require(d["schema"] == "t64.l1.decode.1" and sha(raw).encode() in body[:0x140000], "manifest")
    m = d["image"]
    require(m["base"] == 0x10000000 and len(body) == m["size"] == 66945024 and
            m["segments"] == [[0x140000,58708480],[0x3900000,66940360]] and
            m["save"] == [0x3fe0000,0x4000000] and m["logger"] == [0x3800000,0x3900000], "map")
    logical,wire=convert(body,m["segments"])
    require(not {"_wire","_starts","_split"}.intersection(d),"reserved field")
    if b"LDEC,E,%u,%u,%u,%lx,%lx,%08lx,%08lx,%u,%u,V1,%u\n" in body[:0x140000]:
        require(wire in (1,2),"transfer check requires wire study")
        d["_starts"]=True
    if PROFILE_TAG in body[:0x140000]:
        require(d.get("_starts") and "sampled" in d,"split timing requires guarded story")
        d["_split"]=True
    if wire:
        d["_wire"]=wire
    payload = b"".join(logical[lo:hi] for lo,hi in m["segments"])
    require(sha(payload) == d["capsule"] and sha(payload[:64561168]) == d["source"]["cart_sha"],
            "capsule identity")
    require(not any(body[58708480:0x3900000]+body[66940360:]), "gap or pad")
    if readback is None:
        return d
    folder=Path(readback).parent
    after=Path(readback).read_bytes()
    lines=(folder/"panel-guest-20261212.log").read_bytes().splitlines()
    writes=[v+b"\n" for v in lines if v.startswith((b"T64STATUS,SCREEN,",b"LDEC,"))]
    png=_finished_screen(folder,writes)
    tv=b"T64STATUS,SCREEN,phase=STORY,width=320,height=240,done=%u" in body[:0x140000]
    frame=_read_screen(png,story=tv)
    count=int(writes[-1].split(b",")[-1])
    if tv:
        require(count==128 and "sampled" in d and wire==2
                and writes[-2]==b"T64STATUS,SCREEN,phase=STORY,width=320,height=240,done=128\n"
                and all(w.startswith(b"LDEC,") for w in writes[:-2]),"missing story capture")
    else:
        require(writes[0].startswith(b"T64STATUS,SCREEN,phase=BOOT,width=160,height=32,"),"boot capture")
    require(len(writes)==expected_writes(writes[0 if tv else 1],count,story="sampled" in d,
                                         split=bool(d.get("_split")))
            and 1<=count<=128,"incomplete USB")
    # A final TV screenshot replaces every previous debug packet at this offset.
    for part in (writes[-2:] if tv else writes):
        require(0<len(part)<=512,"unrecognized USB payload")
        frame[:len(part)]=part
    start=m["logger"][0]
    end=start+len(frame)
    require(len(frame)==(153600 if tv else 10240) and len(after)==len(body),"unexpected readback extent")
    require(after[:start]==body[:start] and after[end:]==body[end:] and after[start:end]==frame,
            "unexplained ROM mutation")
    return dict(sha256=sha(after), model=sha(payload), mailbox_offset=start, mailbox_bytes=len(frame),
                **({"wire":wire,"logical_image":sha(logical)} if wire else {}),
                differing=sum(bool(v) for v in frame),packet_sha256=sha(frame),reconstructed=True,unexplained=0)


def check_bus(values):
    before,fast,end,restore,err=[int(x,16) for x in values]
    require(before==restore and fast==end==0xf0305 and err==0,"PI setting or error")


def check_study(lines, media, load_test=False):
    require(len(lines) == (48 if load_test else 16), "page block count")
    rows = []
    for k,row in enumerate(lines):
        require(len(row) == (20 if load_test else 17) and row[:2] == ["S",str(k)], "page block")
        width=6 if load_test else 4
        arm=k//width
        site=(k+arm)%width
        p=site//2
        page,addr=[int(x,16) for x in row[2:4]]
        split,bad,signature,words,first=[int(x) for x in row[4:9]]
        got=int(row[9],16)
        dma,ticks=map(int,row[10:12])
        check_bus(row[12:17])
        load={}
        if load_test:
            active,sp,tail=map(int,row[17:])
            require(active==int(arm in (1,2,5,6)), "SP mode")
            require((0<sp<=tail-4<2**32 and sp*128<ticks) if active else
                    (sp==tail==0), "SP progress")
            load=dict(active=active,sp_issued=sp,sp_bytes=sp*2048,drained=tail)
        require(page==(0x12cc0000,0x13c20000,0x11c60000)[p] and
                addr==(0x230000,0x424800)[site&1]+(0x1300,0x1d00,0x1b00)[p] and
                split==int(arm in ((1,3,4,6) if load_test else (1,2))), "page condition")
        require(0<dma<=ticks<46875000*10 and 0<=signature<=bad<=4096 and
                bad<=words<=(bad-signature)*64+signature and
                0<=first<4096*64 and 0<=got<2**32, "page bounds")
        loc=page-0x10000000-128+(first%64)*4
        want=int.from_bytes(media[loc:loc+4],"big")
        if bad:
            require(want!=got and (signature<bad or
                    (first%64==32 and got>>16==want>>16)), "page witness")
        else:
            require(not first and not got, "page clean")
        rows.append(dict(block=k,page=page,dst=addr,split=split,windows=4096,
                         bad=bad,signature=signature,words=words,first=first if bad else None,
                         got=got if bad else None,want=want if bad else None,dma=dma,ticks=ticks,**load))
    return rows


def check_pulse(rows,media):
    """Validate the data and the treatment. Faults are retained as observations."""
    require(len(rows)==64,"pulse block count")
    tag=media[0x122000:0x122040]
    head=int.from_bytes(tag[:4],"big")
    require(head in (0x55555555,0xaaaa5555,0xffff5555,0x5555) and tag==tag[:4]*16,"pulse identity")
    words=[(0x391fbfa5 ^ (0x10204081*i))&0xffffffff for i in range(64)]
    words[32]=head
    blob=b"".join(w.to_bytes(4,"big") for w in words)
    require(all(media[a-128:a+128]==blob for a in (0x120000,0x121000)),"pulse content")
    report=[]
    for k,row in enumerate(rows):
        require(len(row)==19 and row[:2]==["X",str(k)] and int(row[2],16)==head,"pulse order")
        ticks,dma,bad,first=map(int,row[3:7])
        got=int(row[7],16)
        sig,errors,alien=map(int,row[8:11])
        ever=int(row[11],16)
        up,down=map(int,row[12:14])
        check_bus(row[14:19])
        require(0<dma<=ticks<46875000*10 and 0<=bad<=4096 and bad<=errors<=64*bad and
                0<=alien<=sig<=bad and 0<=ever<=65535 and 0<=first<64*4096 and
                0<=got<2**32 and 0<=up<=8*sig and 0<=down<=8*sig and up+down>=sig and
                (ever&0x5555).bit_count()<=up and (ever&0xaaaa).bit_count()<=down and
                bool(ever)==bool(sig) and bool(ever&~(head^(head>>16)))==bool(alien),"pulse bounds")
        if bad:
            diff=got^words[first%64]
            require(diff and (first%64!=32 or diff>65535 or (sig and not diff&~ever)) and
                    (errors>sig or (first%64==32 and diff<=65535)),"pulse witness")
        else:
            require(not first and not got,"pulse clean")
        r=k//8
        site=(k+r)&7
        report.append(dict(block=k,edge=site<4,bank=site&1,split=((site>>1)^(r>>1))&1,
                     windows=4096,head=head,bad=bad,signature=sig,words=errors,
                     first=first if bad else None,got=got if bad else None,
                     mixed_outside=alien,mask=ever,rising=up,falling=down,dma=dma,ticks=ticks))
    return report


def check_sweep(rows,media,wire,segments):
    require(len(rows)==64 and wire in (1,2), "sweep identity")
    pages={p for lo,hi in segments for p in range(lo,hi,1<<17)}
    starts={lo for lo,hi in segments}
    require(len(pages)==493 and len(starts)==2,"sweep map")
    report=[]
    for k,row in enumerate(rows):
        require(len(row)==18 and row[:3]==["Y",str(k),str(wire)], "sweep order")
        arm=(k+(k>>3))&7
        inside=4096*(arm&1)
        cross=(arm>>1)&1
        n,ticks,dma,bad,words,sig,alien=map(int,row[3:10])
        mask,bus,got=(int(v,16) for v in row[10:13])
        check_bus(row[13:18])
        require(n==32*(493-2*cross) and 0<dma<=ticks<468750000 and 0<=bad<=n and
                bad<=words<=8*bad and 0<=alien<=sig<=bad and 0<=mask<=65535 and
                bool(mask)==bool(sig) and 0<=got<2**32,"sweep bounds")
        want=None
        if bad:
            offset=bus-0x10000000
            page=(offset-inside+16*cross)&-131072
            start=page+inside-16*cross
            require(page in pages and not (cross and page in starts) and
                    0<=offset-start<=28 and offset%4==0, "sweep window")
            want=int.from_bytes(media[offset:offset+4],"big")
            diff=want^got
            at_head=offset==page+inside and diff<65536
            require(diff and (not at_head or (sig and not (diff&~mask))) and
                    (at_head or words>sig) and
                    (not at_head or not (diff&~(want^(want>>16))) or alien),"sweep witness")
        else:
            require(not bus and not got,"sweep clean")
        if not inside and wire==2:
            require(sig==alien,"encoded switch")
        report.append(dict(k=k,bank=arm>>2,interior=inside,cross=cross,windows=n,ticks=ticks,
                           dma=dma,bad=bad,words=words,sig=sig,alien=alien,mask=mask,
                           bus=bus,got=got,want=want))
    return report


def check_distance(rows,media,wire,segments):
    """Check the diagnostic transcript. Data errors are measurements in this mode."""
    require(len(rows)==64 and wire in (1,2), "distance identity")
    pages={p for lo,hi in segments for p in range(lo+131072,hi,131072)}
    require(len(pages)==491,"distance map")
    leads=(0,8,16,24,32,48,64,96,112,120,128,144,224,256,304,512)
    n=len(pages)*32
    report=[]
    for k,row in enumerate(rows):
        g=k>>4
        lead,tail=leads[(k*5+g)&15],128 if g&1 else 16
        require(len(row)==24 and row[:5]==["Z",str(k),str(wire),str(lead),str(tail)],
                "distance order")
        ticks,dma,bad,words=map(int,row[5:9])
        bus,got=(int(v,16) for v in row[9:11])
        counts=list(map(int,row[11:19]))
        check_bus(row[19:24])
        require(0<dma<=ticks<468750000 and 0<=bad<=n and bad<=words<=4*bad
                and all(0<=c<=bad for c in counts)
                and sum(max(counts[i:i+2]) for i in range(0,8,2))<=words
                <=sum(min(bad,sum(counts[i:i+2])) for i in range(0,8,2))
                and 0<=got<2**32,"distance bounds")
        want=None
        if bad:
            offset=bus-0x10000000
            page=offset&-131072
            require(page in pages and offset%4==0 and offset-page<=12,"distance window")
            want=int.from_bytes(media[offset:offset+4],"big")
            diff=got^want
            j=(offset-page)//2
            require(diff and (not (diff>>16) or counts[j]) and (not (diff&65535)
                    or counts[j+1]),"distance witness")
        else:
            require(not bus and not got,"distance clean")
        report.append(dict(k=k,bank=g>>1,lead=lead,tail=tail,windows=n,ticks=ticks,
                           dma=dma,bad=bad,words=words,counts=counts,bus=bus,got=got,want=want))
    return report


def check(log,rom,manifest,console_session=None):
    d=media_check(rom,manifest)
    # Arena bounds are declared in the manifest and bound to this ROM through
    # the manifest digest in START; older manifests fall back to the original
    # constants the decoder was generated with.
    bounds=d.get("arena") or {"low":0xb0000,"high":0x73e1c0}
    arena_low,arena_high=bounds["low"],bounds["high"]
    blob=Path(log).read_bytes()
    lines=blob.decode(errors="replace").splitlines()
    identity=sha(Path(rom).read_bytes())
    require(lines.count("ROM_SHA256="+identity)==1,"ROM binding")
    if console_session is not None:
        require(lines.count("T64RUNNER,SESSION,id="+console_session)==1,"session binding")
    require(not any(l.startswith(("ERROR,","T64BENCH,CRASH")) for l in lines),"guest error")
    ev=[s.split(",")[1:] for s in lines if s.startswith("LDEC,")]
    pin=sha(Path(manifest).read_bytes())
    head,arena,cold=ev[:3]
    require(8<=len(head)<=16 and all(flag in ('0','1') for flag in head[8:]) and head[:5]==["START","1","E3fix-ceea59df",pin,d["capsule"]],"source identity")
    n=int(head[7])
    if "sampled" in d:
        samples = d["sampled"]
        prompt = d["prompt"]
        require(1<=n<=128 and len(samples)==128 and 1<=len(prompt)<128 and
                all(type(i) is int and 0<=i<2048 for i in samples+prompt)
                and samples[:len(prompt)-1]==prompt[1:], "story fixture")
        require(all(k and ev[k-1][:2]==["P",e[1]] for k,e in enumerate(ev)
                    if e[0]=="S" and len(e)>1), "sample packet order")
        require([e for e in ev if e[0]=="S"] ==
                [["S",str(i),str(samples[i-1] if i else prompt[0]),str(samples[i])]
                 for i in range(n)], "on-console feedback")
        ev=[e for e in ev if e[0]!="S"]
    gqa=len(head)>9 and int(head[9])==1
    profile=[]
    if d.get("_split"):
        require(gqa and len(head)==11 and n==128,"split timing mode")
        for j,e in enumerate(ev):
            if e[0]=="C1":
                require(j and ev[j-1][:2]==["A",str(len(profile))],"split timing placement")
                profile.append(e)
        require(len(profile)==n,"split timing length")
        ev=[e for e in ev if e[0]!="C1"]
    edge = len(head) >= 11
    study=[]
    pulse=[]
    sweep=[]
    distances=[]
    if len(head)==16:
        require(all(flag=="1" for flag in head[10:]) and n==1,"distance flags")
        distances=check_distance(ev[4:68],Path(rom).read_bytes(),d.get("_wire"),d["image"]["segments"])
        ev=ev[:4]+ev[68:]
    elif len(head)==15:
        require(all(flag=="1" for flag in head[10:]) and n==1,"sweep flags")
        sweep=check_sweep(ev[4:68],Path(rom).read_bytes(),d.get("_wire"),d["image"]["segments"])
        ev=ev[:4]+ev[68:]
    elif len(head)==14:
        require(all(flag=="1" for flag in head[10:]) and n==1 and "sampled" not in d,"pulse flags")
        pulse=check_pulse(ev[4:68],Path(rom).read_bytes())
        ev=ev[:4]+ev[68:]
    elif len(head)>=12:
        require(all(flag=="1" for flag in head[11:]) and n<=4, "unexpected page test")
        load_test=len(head)==13
        end=4+(48 if load_test else 16)
        study=check_study(ev[4:end],Path(rom).read_bytes(),load_test)
        ev=ev[:4]+ev[end:]
    fixes=[]
    wire=d.get("_wire",0)
    require(not wire or (edge and len(head) in (11,15,16)),"wire mode requires guard")
    starts = d.get("_starts",False)
    require(not starts or len(head)==11,"transfer checks require ordinary decode")
    if edge:
        require(head[10]=="1","guard mode")
        media=Path(rom).read_bytes()
        labels=[128]+list(range(n))
        raw_stride=3 if gqa else 2
        require(len(ev)==5+n*(raw_stride+1),"page record count")
        for j, pos in enumerate(labels):
            row=ev[3+j*(raw_stride+1)]
            require(len(row)==(12 if starts else 10 if wire else 8) and row[:2]==["E",str(pos)],"missing page record")
            if starts:
                require(row[10:]==["V1","33" if pos==128 else "219"],"transfer check count")
            count, repaired=map(int,row[2:4])
            page,dst,got,want=map(lambda x:int(x,16),row[4:8])
            require(1<=count<=(74 if pos==128 else 219) and repaired in (0,1),"page checks")
            if wire:
                require(int(row[8])==wire and 0<=int(row[9])<=count and
                        (wire==1 and not int(row[9]) or wire==2 and not repaired),
                        "wrong transport or reconstruction")
            if repaired:
                lo=page-0x10000000
                require(0<=got<2**32 and got!=want and got>>16==want>>16,"unknown PI error")
                require(lo%131072==0 and any(l<=lo and lo+4<=h for l,h in d["image"]["segments"])
                        and int.from_bytes(media[lo:lo+4],"big")==want,"wrong PI page")
                require(dst%8==0 and (arena_low<=dst<arena_high if pos==128 else
                        any(start<=dst<start+99072 for start in (0x230000,0x424800))),"wrong repair bank")
            else:
                require(not (page or dst or got or want),"spurious PI repair")
            fixes.append(dict(position=pos,checks=count,repairs=repaired,bus=page,dst=dst,got=got,want=want))
            if wire:
                fixes[-1]["restored"]=int(row[9])
            if starts:
                fixes[-1]["starts"]=int(row[11])
        if wire==2:
            require(any(r["restored"] for r in fixes),"all transforms absent")
        ev=[row for row in ev if row[0]!="E"]
    stride=3 if gqa else 2
    require((int(head[5],16)&7) in (0,4) and int(head[6],16)&7==0,"handoff")
    require(1<=n<=128 and len(ev)==4+n*stride and ev[-1]==["DONE","1","1",str(n)],"terminal")
    require(arena[0]=="ARENA" and arena[-1]=="1" and 0<int(arena[-2])<=196608,"scratch space")
    start,size,low,high=[int(x,16) for x in arena[1:-2]]
    require(start<=low==arena_low and high==arena_high and high<=start+size<=8388608,"RDRAM")
    require(cold[0]=="COLD" and cold[-1]=="1" and 0<int(cold[1])<46875000,"cold PI")
    check_bus(cold[2:-1])
    tokens=[]
    for i in range(n):
        line,bus=ev[3+i*stride:5+i*stride]
        require(line[:2]==["T",str(i)] and len(line)==16 and line[-1]=="1","token")
        require(bus[:2]==["P",str(i)],"missing PI")
        check_bus(bus[2:])
        elapsed,pi,sp,wide,calls,sp_bytes,commands,cart,c13,lookups=map(int,line[2:12])
        require(0<pi<elapsed and 0<sp<elapsed and 0<wide<elapsed and elapsed<46875000*9,"ticks")
        require((calls,sp_bytes,commands,cart)==(544,27803392,219,13737984),"traffic ledger")
        require((c13,lookups)==(d["c13"][i],d["valid_rows"][i]),"patch or Engram")
        routes=bytes(e for pair in d["routes"][i] for e in pair)
        require(len(routes)==30 and max(routes)<29 and
                all(x!=y for x,y in d["routes"][i]),"route oracle")
        require(int(line[12],16)==d["crc"][i] and int(line[13],16)==crc32(routes)
                and int(line[14])==d["top"][i],"logit, route or winner")
        attention={}
        if gqa:
            a=ev[5+i*stride]
            require(len(a)==6 and a[:2]==["A",str(i)],"missing GQA record")
            t,b,c,u=map(int,a[2:])
            expected=84*(32+256+576*((i+8)//8)+32+512+64*(i+1)+512)
            require(0<u<t<elapsed and b==expected and c==126,"GQA service or traffic")
            attention=dict(att_ticks=t,att_bytes=b,att_calls=c,imem_ticks=u)
            if profile:
                attention["cpu_profile"]=split_profile(profile[i],i,elapsed,pi,sp,t)
        tokens.append(dict(position=i,ticks=elapsed,pi=pi,sp=sp,wide=wide,sp_calls=calls,
                           sp_bytes=sp_bytes,pi_commands=commands,pi_bytes=cart,corrected=c13,rows=lookups,**attention))
    mode = "teacher forced"
    if "sampled" in d:
        mode = "prompt then on-device sampling" if n>=len(prompt) else "partial prompt"
    return dict(evidence="PHYS" if console_session else "EMU",scope=mode+", real staged Engram rows, no SD",
                **({"prompt_length":len(prompt),"generated":max(0,n+1-len(prompt))} if "sampled" in d else {}),
                rom=identity,manifest=pin,capsule=d["capsule"],log=sha(blob),arena=arena[1:-1],
                positions=n,cold=int(cold[1]),pipeline=bool(len(head)>8 and int(head[8])),tokens=tokens,**({"gqa_rsp":gqa} if len(head)>9 else {}),
                **({"pulse":pulse} if pulse else {}), **({"page_study":study} if study else {}),
                **({"wire":wire} if wire else {}), **({"sweep":sweep} if sweep else {}),
                **({"distances":distances} if distances else {}),
                **({"page_guard":fixes} if edge else {}))


if __name__=="__main__":
    print(json.dumps(check(*sys.argv[1:]),indent=2))
