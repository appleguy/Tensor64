"""Lower admitted all-visit records to the existing C placement and action reader."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GUEST = ROOT/"benchmarks/n64/tinybrain_staged_native"
PLANNER = ROOT/"codesign/planner"
sys.path[:0] = [str(PLANNER),str(GUEST),str(ROOT)]

import flow
import shape
import timing
from codesign.tick_e2e import joint_guest as jg
from joint_placement_reader import compile_placement, layout_c, span


def demand(catalog, token, slots):
    machine = flow.Flow(catalog,[token["visits"]],set(),slots)
    by_edge = {(u.step,u.obj):u.end for u in machine.uses}
    steps = [i for i,(name,_,_) in enumerate(catalog.steps(token["visits"]))
             if name.startswith("visit")]
    return [[(name,by_edge[step,name],list(zip(machine.loads[load].cards,
                                             machine.loads[load].lengths)))
             for name,load in members]
            for step,members in zip(steps,machine.members,strict=True)]


def lower(doc, source, cart_bytes, *, suffix="", declarations=True, storage_bytes=None):
    model = doc["model"]
    placement = compile_placement(doc["placement"],model,doc["grant"])
    if len(source)!=len(doc["visits"]):
        raise ValueError("visit count differs from admitted Flow")
    begin,end=span(doc["arena"])
    if storage_bytes is not None and (type(storage_bytes) is not int or storage_bytes < end):
        raise ValueError("generated storage smaller than expert grant")
    if not ("visits"+suffix).isascii() or not ("visits"+suffix).isidentifier():
        raise ValueError("invalid visit table name")
    if begin != 0:
        raise ValueError("host arena must be relative to RDRAM offset zero")
    transient = tuple(map(span,doc["transient"]))
    windows = tuple(map(span,doc["grant"]["windows"]))
    for i,(lo,hi) in enumerate(transient):
        if hi>end or any(a<hi and lo<b for a,b in windows+transient[:i]):
            raise ValueError("transient aliases the retained grant or another landing")
    slots = {ident:position for position,ident in enumerate(
        ident for layer in doc["placement"]["layers"] for ident in layer["slots"])}
    text, visits, expected = [], [], []
    request_cap = hits = moves = pi_bytes = 0
    for i,(visit,route) in enumerate(zip(doc["visits"],source,strict=True)):
        layer=visit["layer"]
        if (visit["visit"]!=i or not 0<=layer<model["layers"] or
                model["expert_layers"][layer]["group"]!=route[0][0].partition(".")[0]):
            raise ValueError("visit crosses its admitted layer")
        first,last=placement.starts[layer:layer+2]
        objects,fragments,requests=[],[],[]
        for rank,(o,(name,user,cuts)) in enumerate(zip(visit["objects"],route,strict=True)):
            if (o["object"],o["consumer"],o["rank"]) != (name,user,rank):
                raise ValueError("object identity, consumer or rank differs from Flow")
            slot=slots[o["slot"]] if o["slot"] is not None else len(placement.slots)
            size=sum(n for _,n in cuts)
            base=o["base"]
            if slot<len(placement.slots):
                item=placement.slots[slot]
                if (not first<=slot<last or (base,size)!=(item.base,item.size)
                        or item.allocation[1]>end or not o["retain"]):
                    raise ValueError("retained object outside its ranked guarded slice")
            elif (base,base+size) not in transient or o["hit"] or o["retain"]:
                raise ValueError("transient object outside its landing")
            objects.append(f'{{{json.dumps(name)},{base}u,{size}u,{slot}u,{user}u,{int(o["hit"])}}}')
            hits+=o["hit"]
            offset=0
            for f,(src,n) in zip(o["fragments"],cuts,strict=True):
                j=len(fragments)
                if ((f["request"],f["source"],f["bytes"],f["offset"])!=(j,src,n,offset)
                        or not 0<=src<src+n<=cart_bytes):
                    raise ValueError("fragment differs from exact Flow cartridge cut")
                fragments.append(f"{{{rank}u,{src}u,{offset}u,{n}u}}")
                requests.append((o,src,n,offset))
                offset+=n
        request_cap=max(request_cap,len(fragments))
        if not 0<len(fragments)<=255:
            raise ValueError("visit exceeds jg_cursor slot indices")
        handback=[slots[k] for k in visit["handback"]]
        visited=[]
        for req,op,cart,ram in visit["actions"]:
            if (not 0<=req<len(fragments) or (cart,ram)!=(req,req) or
                    op not in ("PI_ISSUE","PI_JOIN_RESTORE","USE","RELEASE")):
                raise ValueError("not a checked catalog action")
            o,src,n,offset=requests[req]
            if op=="PI_ISSUE":
                expected.append(f"PI,{i},{req},{src},{o['base']+offset},{n}")
                moves+=1
                pi_bytes+=n
            elif op=="USE":
                expected.append(f"USE,{i},{req},{o['consumer']},{o['object']},{src},{n},{int(o['hit'])}")
                visited.append(req)
        if visited!=list(range(len(fragments))):
            raise ValueError("consumer fragment order differs from Flow")
        for ret in handback:
            expected.append(f"HANDBACK,{i},{ret}")
        symbol = f"{suffix}{i}"
        text.extend((f'static const struct object obj{symbol}[]={{{",".join(objects)}}};',
                     f'static const struct fragment frag{symbol}[]={{{",".join(fragments)}}};',
                     jg.array(f"actions{symbol}",visit["actions"]),
                     f'static const unsigned ret{symbol}[]={{{",".join(map(str,handback)) or "0"}}};'))
        visits.append(f'{{{layer}u,{len(objects)}u,{len(fragments)}u,{len(handback)}u,'
                      f'obj{symbol},frag{symbol},actions{symbol},sizeof(actions{symbol})/sizeof(*actions{symbol}),ret{symbol}}}')
    prelude=f"""#include "joint_guest_consumer.h"
{layout_c(placement)}
enum {{ MAX_REQUESTS={request_cap}, ARENA_BYTES={storage_bytes or end}, CART_BYTES={cart_bytes},
       VISIT_COUNT={len(visits)} }};
struct object {{ const char *identity; unsigned base,size,slot,consumer; bool hit; }};
struct fragment {{ unsigned object,source,offset,size; }};
struct visit {{
    unsigned layer,objects_count,requests,returns;
    const struct object *objects;
    const struct fragment *fragments;
    const struct jg_action *rows;
    size_t length;
    const unsigned *handback;
}};
"""
    stats=dict(visits=len(visits),objects=sum(map(len,source)),hits=hits,pi=moves,bytes=pi_bytes,
               retained_slots=len(placement.slots))
    tables = (prelude if declarations else "") + "\n".join(text)
    tables += "\nstatic const struct visit visits" + suffix + "[]={" + ",".join(visits) + "};"
    return tables, expected+["DONE"],stats


def negative(doc,source,cart_bytes):
    for row,key,value in ((["visits",0],"layer",1),
                          (["visits",0,"objects",0,"fragments",0],"source",4)):
        bad=deepcopy(doc)
        cur=bad
        for step in row:
            cur=cur[step]
        cur[key]=value
        try:
            lower(bad,source,cart_bytes)
        except ValueError:
            continue
        raise AssertionError("accepted crossed layer or substituted cartridge fragment")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("cart",type=Path)
    parser.add_argument("exports",nargs="+",type=Path)
    parser.add_argument("--receipt",type=Path,required=True)
    args=parser.parse_args()
    blob_bytes=args.cart.stat().st_size
    catalog=shape.Shape()
    expected=catalog.manifest["files"]["cart.bin"]
    checksum=subprocess.check_output(["zhash",args.cart],text=True).split()[0]
    if (blob_bytes,checksum)!=(expected["bytes"],expected["sha256"]):
        raise ValueError("cart payload differs from the N1 manifest")
    docs=[json.loads(file.read_text()) for file in args.exports]
    widest=max(span(doc["arena"])[1] for doc in docs)
    if widest % timing.SLOT:
        raise ValueError("Flow witness arena is not a whole number of slots")
    source=demand(catalog,shape.routes()[0][0],widest//timing.SLOT)
    case_uses=[]
    with TemporaryDirectory(dir=args.receipt.parent, prefix="n1-host-") as work, \
            args.receipt.open("w") as receipts:
        for file,doc in zip(args.exports,docs,strict=True):
            if doc["model"]["image"]!=catalog.manifest["export_sha256"]:
                raise ValueError("plan refers to a different cartridge image")
            prelude,wanted,stats=lower(doc,source,blob_bytes)
            negative(doc,source,blob_bytes)
            source_c=(HERE/"pass_n1_host.c").read_text().replace("/* PASS_TABLES */",prelude)
            binary=Path(work)/"pass-host"
            subprocess.run(["cc","-std=c11","-O1","-I",str(GUEST),
                            "-x","c","-","-o",binary],input=source_c,text=True,check=True)
            lines=subprocess.check_output([binary,args.cart,"0"],text=True).splitlines()
            assert lines==wanted
            faults=[subprocess.check_output([binary,args.cart,str(i)],text=True).splitlines()[-1]
                    for i in (1,2)]
            assert all(f.startswith(f"RETAIN,1,{i},") for i,f in enumerate(faults,1))
            case_uses.append([line.rsplit(",",1)[0] for line in lines if line.startswith("USE,")])
            print(file.stem,json.dumps(stats),*faults)
            print(file.stem,*lines,*faults,sep="\n",file=receipts)
    assert all(keys==case_uses[0] for keys in case_uses)


if __name__ == "__main__":
    main()
