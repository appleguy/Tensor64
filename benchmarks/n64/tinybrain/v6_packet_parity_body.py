"""Matched signed-Q6 reader, with actual expanded Q4_K Q/K/O bands on Flux."""
from argparse import ArgumentParser
from collections import Counter
import inspect
import json
from pathlib import Path
import subprocess
import sys

from v6_packet_parity import BLOB,HERE,Q4,READER,SCALE,panel
from v6_packet_parity_free import alignment,check,describe,validate,wire
from v6_packet_parity_bytes import run as render_tapes


def body_reader(reader):
    def once(key,replacement):
        nonlocal reader
        if reader.count(key)!=1:
            raise ValueError("missing body hook: "+key)
        reader=reader.replace(key,replacement)
    anchor="static int project_as("
    once(anchor,(HERE/"v6_packet_parity_body.h").read_text()+"\n"+anchor)
    anchor="    const int stride = row_size(type, cols);"
    once(anchor,"""    if (type == Q4_K && !jobs[0].packed)
        return body_project(offset,cols,rows,jobs,count);
"""+anchor)
    once("y = tb_v8_dot_q4(row, jobs[t].in, cols);","abort();")
    once("    int p,prompt[128];\n    if (argc!=3 || !(model=","""    int p,prompt[128];
    if (argc != 4) return 9;
    body_packets=mmap(NULL,LAYERS*BODY_BANDS*BODY_PACKET,PROT_READ,MAP_PRIVATE,atoi(argv[3]),0);
    if (body_packets==MAP_FAILED) return 10;
    if (!(model=""")
    once("if (token<0 || position!=p) return 4;","if (token<0 || position!=p || body_checks!=3*LAYERS) return 4;")
    return reader


def pack_body(image):
    from gguf import GGUFReader
    reader=GGUFReader(str(image))
    tensors={t.name:t for t in reader.tensors}
    fd=os.memfd_create("body-planes")
    checks=0
    exceptions=[]
    try:
        for layer in range(12):
            for role,n in (("q",768),("k",256),("output",768)):
                t=tensors[f"blk.{layer}.attn_{role}.weight"]
                if t.tensor_type.name!="Q4_K" or tuple(t.shape)!=(768,n):
                    raise ValueError("body geometry changed")
                raw=memoryview(reader.data)[t.data_offset:t.data_offset+t.n_bytes]
                for b in range(n//64):
                    native=raw[b*27648:(b+1)*27648]
                    encoded=encode_band("gate4",native)  # Identical 64 × 768 geometry
                    if len(encoded)!=28416 or os.write(fd,encoded)!=28416:
                        raise ValueError("incomplete 64-row packet")
                    for offset in range(0,len(native),144):
                        for field,h in zip(("d","dmin"),struct.unpack_from("<HH",native,offset)):
                            if h&0x7c00==0x7c00:
                                raise ValueError("nonfinite body scale")
                            if not 0x0400<=h<0x7c00:
                                exceptions.append([layer,role,b,offset//432,(offset//144)%3,field,h])
                        checks+=1
        if checks!=64512 or os.fstat(fd).st_size!=9547776:
            raise ValueError("missing Q/K/O blocks")
        print(json.dumps(dict(blocks=checks,bytes=os.fstat(fd).st_size,
                             fields=["layer","role","band","row_in_band","slab","scale","bits"],
                             exceptions=exceptions)),flush=True)
        return fd
    except BaseException:
        os.close(fd)
        raise


def packet_encoder():
    from codesign.event_sim import v6_consumer_pack as p
    return (f"NATIVE={p.NATIVE!r}\nPACKET={p.PACKET!r}\nSHAPES={p.SHAPES!r}\n"
            +"\n".join(inspect.getsource(f) for f in
                       (p._q4_coeff,p.encode_tile,p.encode_band,pack_body)))


def original(broad,output):
    pc=json.loads((broad/"lengths.json").read_text())["v6"]
    prompts={k[1:]:x[0] for k,x in panel((broad/"v6.tsv").read_text(),pc).items()}
    if len(prompts)!=64:
        raise ValueError("expected complete Broad64")
    before=(output/"routes.tsv").read_text()
    lengths=json.loads((output/"lengths.json").read_text())["v6"]
    return prompts,before,validate(before,lengths,prompts)


def generate(broad,output):
    prompts,_,_=original(broad,output)
    probe=wire(prompts,body_reader,packet_encoder())
    raw=subprocess.check_output(
        ["fleet-ssh","flux","/mnt/d/t64/lmeval-20261226/venv/bin/python","-B","-"],input=probe,text=True)
    metadata,samples=raw.splitlines()
    arm,rows=json.loads(samples)
    if arm!="body":
        raise ValueError("unexpected arm")
    tape,_=check(rows,prompts)
    (output/"body-planes.json").write_text(metadata+"\n")
    (output/"body-routes.tsv").write_text(tape)
    (output/"body-lengths.json").write_text(json.dumps(dict(v6=[r for r,_ in rows]),indent=2)+"\n")
    print(describe(rows),flush=True)
    render_tapes(broad,output,["body"])


def first_routes(previous,current,a,b):
    """Count observed decisions only up to and including the first changed ID.

    The prefill order within one 32-row block is layer, then input row.
    Separate the omitted final-layer rows from the production shortcut.
    """
    def prefill(tape):
        out={}
        for line in tape.splitlines():
            fields=line.split("\t")
            if fields[4]=="0":
                ids=tuple(map(int,fields[7].split(",")))
                out[fields[1]]=[ids[i:i+4] for i in range(0,len(ids),4)]
        return out
    before,after=prefill(previous),prefill(current)
    stages=("prefill","omitted","first","decode")
    totals={stage:dict(layers=0,ordered=0,sets=0,
                       first_ordered_layer=Counter(),first_set_layer=Counter(),
                       eligible=0) for stage in stages}
    details={}
    for name,left in a.items():
        right=b[name]
        p=left[0].n_input
        if not p==right[0].n_input or not len(before[name])==len(after[name])==12*p:
            raise ValueError("wrong prefill routes")
        record=details[name]={"first_changed_prediction":None}
        def compare(stage,index,layer,u,v):
            stats=totals[stage]
            if stage not in record:
                record[stage]={"ordered":None,"sets":None}
                stats["eligible"]+=1
            stats["layers"]+=1
            for metric,field,changed in (("ordered","first_ordered_layer",u!=v),
                                         ("sets","first_set_layer",set(u)!=set(v))):
                if changed:
                    stats[metric]+=1
                    if record[stage][metric] is None:
                        record[stage][metric]=[index,layer]
                        stats[field][layer]+=1
        for start in range(0,p-1,32):
            for layer in range(12):
                for token in range(start,min(start+32,p-1)):
                    idx=token*12+layer
                    compare("omitted" if layer==11 else "prefill",token,layer,
                            before[name][idx],after[name][idx])
        for step,(x,y) in enumerate(zip(left,right)):
            if x.input_id!=y.input_id:
                raise ValueError("consumed history differs")
            for layer,(u,v) in enumerate(zip(x.layers,y.layers,strict=True)):
                compare("first" if not step else "decode",step,layer,u,v)
            if x.next_id!=y.next_id:
                record["first_changed_prediction"]=step
                break
    return totals,details


def report(broad,output):
    prompts,previous,a=original(broad,output)
    tape=(output/"body-routes.tsv").read_text()
    lengths=json.loads((output/"body-lengths.json").read_text())["v6"]
    b=validate(tape,lengths,prompts)
    vs=alignment(a,b)
    stages,details=first_routes(previous,tape,a,b)
    if sum(stages[k]["sets"] for k in ("first","decode"))!=vs["sets_changed"]:
        raise ValueError("partial decision comparison")
    planes=json.loads((output/"body-planes.json").read_text())
    exceptions=planes["exceptions"]
    by_kind=Counter("zero" if h&32767==0 else "subnormal" if h&32767<1024 else "negative"
                    for *_,h in exceptions)
    tiles={(layer,role,b,row//8,s) for layer,role,b,row,s,_,_ in exceptions}
    score=dict(evidence="Matched free host reader arithmetic",q4=Q4,q8=BLOB,reader=READER,scale=SCALE,
               context=128,kv="FP16",sampling="greedy, first maximum, stops 1 or 7, no suppression",
               blocks=planes["blocks"],bytes=planes["bytes"],
               scales_outside_positive_normal=by_kind,exception_tiles=len(tiles),
               body=describe([(r,None) for r in lengths]),packet_vs_body=vs,stages=stages,
               coordinate="Zero-based [input row, layer] for prefill and omitted, [prediction, layer] otherwise.",
               first_by_record=details)
    (output/"body.json").write_text(json.dumps(score,indent=2)+"\n")
    return score


if __name__=="__main__":
    sys.path.insert(0,str(HERE.parents[2]))
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("broad",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--summary-only",action="store_true")
    args=parser.parse_args()
    if not args.summary_only:
        generate(args.broad,args.output)
    print(report(args.broad,args.output)["packet_vs_body"])

# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.23.2
