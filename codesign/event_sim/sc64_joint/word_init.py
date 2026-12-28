"""Verify local RAM geometry and initialization without emitting program contents."""
import json
from pathlib import Path
import re
import sys


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def output_registers(edi):
    """Count only separately inferred FD cells named for the read hold."""
    return len(re.findall(r'\(instance (?:\(rename )?ram_output_ret_\d+ [^\n]*\(cellRef FD\w+ ', edi))


def output_pins(edi):
    """Follow both the held RAM net and the direct synchronous output."""
    net = (r'\(net \(rename (?P<name>ram_o(?:utput)?)_(?P<bit>\d+) '
           r'"(?P=name)\[(?P=bit)\]"\) \(joined(?P<ports>[^\n]*(?:\n[^\n]*)?)')
    outputs = []
    for match in re.finditer(net, edi):
        pin = re.search(r'\(portRef DO(\d+) \(instanceRef ram_ram_0_([01])\)\)', match["ports"])
        if pin:
            outputs.append((int(match["bit"]), int(pin[2]), int(pin[1])))
    return sorted(outputs)


def inspect(impl,init,reference=None):
    edi=(impl/"sc64_impl1.edi").read_text(errors="replace")
    srr=(impl/"sc64_impl1.srr").read_text(errors="replace")
    mrp=(impl/"sc64_impl1.mrp").read_text(errors="replace")
    widths={int(a):int(w) for a,w in re.findall(
        r"-Contains EBR ram_ram_0_([01]):\s+TYPE= PDPW8KC,\s+Width=\s*(\d+),\s+Depth_R=\s*512",mrp)}
    check(widths=={0:18,1:14},"wrong memory geometry")
    check("Opening data file ../../../sw/cic/build/cic.mem" in srr,"missing synthesis input")
    rows=init.read_text().splitlines()
    check(0<len(rows)<=512 and all(re.fullmatch("[0-9A-Fa-f]{8}",x) for x in rows),"wrong word format")
    expected=[int(x,16) for x in rows]
    lane_bits=[]
    nonzero=0
    for k,width in widths.items():
        name="ram_ram_0_"+str(k)
        head="(instance "+name+" (viewRef PRIM (cellRef PDPW8KC "
        check(edi.count(head)==1,"expected one memory instance")
        instance=edi.split(head)[1].split("(instance ")[0]
        fields=re.findall(r'\(property INITVAL_([0-9a-fA-F]{2}) \(string "0x([0-9A-Fa-f]{80})"',instance)
        slices={int(a,16):int(x,16) for a,x in fields}
        check(len(fields)==32 and sorted(slices)==list(range(32)),"incomplete initialization")
        nonzero+=sum(bool(x) for x in slices.values())
        lane=[(slices[i//16]>>(20*(i%16))) & ((1<<18)-1) for i in range(512)]
        lane_bits.append((k,width,lane))
    # Check the EDIF spelling of each output connection independently.
    outputs = output_pins(edi)
    check(outputs==[(i,i//18,(i+9)%18) for i in range(32)],"output pin mapping changed")
    reconstructed=[sum((v[i]&((1<<w)-1))<<(18*k) for k,w,v in lane_bits) for i in range(512)]
    errors=sum(a!=b for a,b in zip(expected,reconstructed))
    other=sum(v!=0 for v in reconstructed[len(rows):])
    check(errors==0 and other==0,f"mismatched source words {errors}, nonzero tail {other}")
    result = dict(metrics=dict(edif_fields=edi.count("(property INITVAL_"),
         mapped_bits=sum(widths.values()),connected_bits=len(outputs),
         init_fields=64,nonzero_fields=nonzero,source_words=len(rows),word_errors=errors,
         padding_words=512-len(rows),padding_errors=other),widths=widths)
    if reference is not None:
        prior = (reference / "sc64_impl1.edi").read_text(errors="replace")
        result["metrics"].update(reference_read_hold_ff=output_registers(prior),
                                 candidate_read_hold_ff=output_registers(edi))
    return result


if __name__=="__main__":
    print(json.dumps(inspect(*(Path(x) for x in sys.argv[1:])),indent=2))
