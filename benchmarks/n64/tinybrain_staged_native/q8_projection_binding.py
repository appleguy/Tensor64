"""Data lowering and receipt checks for original Q8 full projection."""
from codesign.tick_e2e import joint_guest as j

OPS=("PI_ISSUE","PI_JOIN_RESTORE","USE","RELEASE")


def emit(doc):
    from q8_projection_plan import geometry
    windows=doc["windows"]
    tensor=doc["tensor"]
    cols,rows=tensor["dims"]
    computed=list(geometry(tensor,doc["landing"]))
    if len(windows)!=len(computed):
        raise ValueError("full projection does not cover all native reads")
    declarations, table = [], []
    for i,(w,(want,sector,_)) in enumerate(zip(windows,computed,strict=True)):
        if any(w[k]!=v for k,v in want.items()) or sector!=doc["sector"]:
            raise ValueError("planned window differs from native rows or sector carry")
        packets=w["packets"]
        cart=[]; end=0
        for p in packets:
            cart.append([end,end+p["padded"]])
            end+=p["padded"]
        if w["cart"]!=cart:
            raise ValueError("cart scratch windows differ from admitted sectors")
        declarations.append(f'static const struct q8_request q8_packets{i}[]={{'+
          ",".join("{%du,%du,%du,%du}"%(p["file"],p["bytes"],p["skip"],p["padded"]) for p in packets)+"};")
        declarations.append(f'static const unsigned q8_cart{i}[]={{'+
                            ",".join(str(lo) for lo,_ in cart)+"};")
        names=[]
        for rams,name in enumerate(("one","two"),1):
            arm=w["arms"][name]
            expected=[[r*doc["landing"],(r+1)*doc["landing"]] for r in range(rams)]
            if arm["ram"]!=expected:
                raise ValueError("planned PI landing range differs from host array")
            for req,op,c,ram in arm["actions"]:
                if not 0<=req<len(packets) or req!=c or op not in OPS or not 0<=ram<rams:
                    raise ValueError("invalid full Q8 action")
            names.append(f"q8_{name}_{i}")
            declarations.append(j.array(names[-1],arm["actions"]))
        table.append(f'{{{w["source"]}u,{w["bytes"]}u,{w["retained"]}u,{len(packets)}u,'
                     f'q8_packets{i},q8_cart{i},{{{",".join(names)}}},'
                     "{"+",".join(f"Q8_LENGTH({n})" for n in names)+"}}")
    defs=(f"#define Q8_FULL 1\n#define Q8_REQUESTS {max(len(w['packets']) for w in windows)}\n"
          f"#define Q8_CART_BYTES {max(w['cart'][-1][1] for w in windows)}\n"
          f"enum {{ Q8_Q_FIRST={tensor['offset']}, Q8_Q_SKIP=0, Q8_COLS={cols}, Q8_ROWS={rows} }};\n"
          f'_Static_assert(Q8_HOME=={doc["landing"]} && Q8_SECTOR=={doc["sector"]},'
          ' "Q8 host geometry");\n')
    data="\n".join(declarations)+"\nstatic const struct q8_window q8_windows[]={"+",\n".join(table)+"};"
    return defs,data


def check(trace,doc,control):
    def rows(s,key):
        return [r for r in s.splitlines() if r.startswith(key+",")]
    one,two=trace.split("ARM,two\n")
    old,_=control.split("ARM,two\n")
    assert rows(one,"ROUTE")==rows(two,"ROUTE")==rows(old,"ROUTE") and rows(one,"ROUTE")
    assert rows(one,"DONE")==rows(two,"DONE")
    done = rows(one,"DONE")[0].split(",")
    assert done[:4]==rows(old,"DONE")[0].split(",")[:4]
    assert int(done[2])==len(rows(one,"ROUTE"))
    assert rows(one,"PROJECTION")==rows(two,"PROJECTION") and len(rows(one,"PROJECTION"))==1
    for name,stream in (("one",one),("two",two)):
        expected,edges=[],[]
        for probe in (1,0):
            for i,w in enumerate(doc["windows"]):
                if w["retained"]:
                    edges.append(f'EDGE,{probe},{i},{w["source"]-w["retained"]},{w["retained"]}')
                for req,op,c,r in w["arms"][name]["actions"]:
                    p=w["packets"][req]
                    expected.append((probe,i,OPS.index(op),req,p["file"],p["padded"],c,r))
        receipts=[r.split(",")[1:] for r in rows(stream,"ACT")]
        assert [tuple(map(int,r[:-2])) for r in receipts]==expected
        bases={i:set() for i in range(2)}
        for rec,exp in zip(receipts,expected,strict=True):
            if exp[2]==OPS.index("PI_ISSUE"):
                addr=int(rec[-2],16)
                assert addr%64==0
                bases[exp[-1]].add(addr)
            if exp[2]==OPS.index("USE"):
                held=int(rec[-1])
                assert held!=exp[-1]+1
                if name=="one":
                    assert held==0
        assert rows(stream,"EDGE")==edges
        assert all(len(bases[i])==1 for i in range(1 if name=="one" else 2))
        addresses=sorted({b for group in bases.values() for b in group})
        if name=="two":
            assert len(addresses)==2 and addresses[1]-addresses[0]==doc["landing"]
            active=sum(int(r[-1])!=0 for r,e in zip(receipts,expected) if e[2]==OPS.index("USE"))
            assert active>0
            print("two-landing pending successor at copy",active)
    assert "FAULT,projection retained cart,PI,landing" in rows(two,"FAULT")
    print(*rows(one,"PROJECTION"),*rows(one,"DONE"),*rows(two,"FAULT"),sep="\n")
