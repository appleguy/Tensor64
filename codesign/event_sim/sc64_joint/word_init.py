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


WORDS = ("ram_ram_0_0", "ram_ram_0_1")
PAIR = ("ram_pair_0", "ram_pair_1")
BYTES = ("ram_ram_0_0", "ram_1_ram_1_0_0", "ram_2_ram_2_0_0", "ram_3_ram_3_0_0")


def geometry(mrp):
    cells = re.findall(r"-Contains EBR (ram_\w+):\s+TYPE= PDPW8KC,\s+Width=\s*(\d+),\s+Depth_R=\s*512\b", mrp)
    for names, sizes in ((WORDS, (18, 14)), (BYTES, (8, 8, 8, 8)), (PAIR, (16, 16))):
        if sorted((name, int(n)) for name, n in cells) == sorted(zip(names, sizes)):
            return names, dict(enumerate(sizes))
    raise ValueError("wrong memory geometry")


def output_pins(edi, names=WORDS):
    """Follow both the held RAM net and the direct synchronous output."""
    net = (r'\(net \(rename (?P<name>ram_o(?:utput)?)_(?P<bit>\d+) '
           r'"(?P=name)\[(?P=bit)\]"\) \(joined(?P<ports>[^\n]*(?:\n[^\n]*)?)')
    outputs = []
    for match in re.finditer(net, edi):
        pin = re.search(r'\(portRef DO(\d+) \(instanceRef (ram_\w+)\)\)', match["ports"])
        if pin and pin[2] in names:
            outputs.append((int(match["bit"]), names.index(pin[2]), int(pin[1])))
    return sorted(outputs)


def pair_inputs(edi):
    """Check scalar nets at the two explicit EBRs, including the low address toggle."""
    nets = {}
    active = None
    for line in edi.splitlines():
        if "(net " in line:
            match = re.search(r'\(net (?:\(rename \w+ "([^"]+)"\)|(\w+)) \(joined', line)
            active = (match[1] or match[2]) if match else None
        if "(instanceRef ram_pair_" not in line:
            continue
        pin = re.search(r'\(portRef ((?:DI|BE|ADW|ADR)\d+|CEW) \(instanceRef ram_pair_([01])\)\)', line)
        if pin:
            key = int(pin[2]), pin[1]
            check(key not in nets, "ambiguous byte port")
            nets[key] = active
    expected = {}
    for bank in (0, 1):
        expected[bank, "CEW"] = "ram_store"
        for i in range(16):
            expected[bank, f"DI{i+i//8}"] = f"dbus_wdata[{16*bank+i}]"
        for i in range(2):
            expected[bank, f"BE{i}"] = f"dbus_wmask[{2*bank+i}]"
        for i in range(9):
            expected[bank, f"ADW{i}"] = f"dbus_addr[{i+2}]"
            expected[bank, f"ADR{i+4}"] = f"ram_addr[{i}]" if i else "ram_read_index[0]"
    for key, value in expected.items():
        check(nets.get(key) == value, f"unexpected port on {key}")
    return len(expected)


def inspect(impl,init,reference=None):
    edi=(impl/"sc64_impl1.edi").read_text(errors="replace")
    srr=(impl/"sc64_impl1.srr").read_text(errors="replace")
    mrp=(impl/"sc64_impl1.mrp").read_text(errors="replace")
    names, widths = geometry(mrp)
    stride = widths[0]
    if names != PAIR:
        check("Opening data file ../../../sw/cic/build/cic.mem" in srr,"missing synthesis input")
    rows=init.read_text().splitlines()
    check(0<len(rows)<=512 and all(re.fullmatch("[0-9A-Fa-f]{8}",x) for x in rows),"wrong word format")
    expected=[int(x,16) for x in rows]
    lane_bits=[]
    nonzero=0
    for k,width in widths.items():
        name=names[k]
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
    outputs = output_pins(edi, names)
    if names == PAIR:
        pins = [(i, i//16, i%8 + (9 if i%16 < 8 else 0)) for i in range(32)]
        for _, _, lane in lane_bits:
            check(all((word & 0x20100) == 0 for word in lane), "populated parity cell")
            lane[:] = [(word & 255) | ((word >> 1) & 0xff00) for word in lane]
    else:
        pins = [(i, i//stride, (i%stride+9)%18) for i in range(32)]
    check(outputs == pins, "output pin mapping changed")
    reconstructed=[sum((v[i]&((1<<w)-1))<<(stride*k) for k,w,v in lane_bits) for i in range(512)]
    errors=sum(a!=b for a,b in zip(expected,reconstructed))
    other=sum(v!=0 for v in reconstructed[len(rows):])
    check(errors==0 and other==0,f"mismatched source words {errors}, nonzero tail {other}")
    result = dict(metrics=dict(edif_fields=edi.count("(property INITVAL_"),
         mapped_bits=sum(widths.values()),connected_bits=len(outputs),
         init_fields=32*len(names),local_ebrs=len(names),nonzero_fields=nonzero,source_words=len(rows),word_errors=errors,
         padding_words=512-len(rows),padding_errors=other),widths=widths)
    if names == PAIR:
        result["metrics"].update(paired_input_pins=pair_inputs(edi), parity_cells=4*512)
    if reference is not None:
        prior = (reference / "sc64_impl1.edi").read_text(errors="replace")
        result["metrics"].update(reference_read_hold_ff=output_registers(prior),
                                 candidate_read_hold_ff=output_registers(edi))
    return result


if __name__=="__main__":
    print(json.dumps(inspect(*(Path(x) for x in sys.argv[1:])),indent=2))
