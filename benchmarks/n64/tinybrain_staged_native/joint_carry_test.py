"""Compare generated carry policies through the joint guest reader to STOP."""

import argparse
from pathlib import Path
from statistics import mean

import ahead_resident_test as ahead
import joint_carry_v8 as carry
import joint_guest_build as guest
from joint_guest_test import emitted_sd
from joint_placement_test import b10, check, lines, numbers
from resident_frequency_build import edit

DIGITS = "0123456789abcdefghijklmnopqrstuvw"


def instrument(source, *, fault=False):
    source = edit(source, "        rh.phase=phase;\n#ifdef MULTI", """        uint32_t start=ticks;
        uint64_t sd_wait=controller.sd_ticks, pi_wait=controller.pi_ticks;
        rh.phase=phase;
#ifdef MULTI""")
    source = edit(source, "               pi_bytes-pb,x->fills,x->fill_bytes,x->hits,x->hit_bytes);",
                  """               pi_bytes-pb,x->fills,x->fill_bytes,x->hits,x->hit_bytes);
        printf("CLOCK,%u,%u,%llu,%llu\\n",phase,(unsigned)(ticks-start),
               (unsigned long long)(controller.sd_ticks-sd_wait),
               (unsigned long long)(controller.pi_ticks-pi_wait));""")
    marker = "    if (jg_run(&cursor,&row,1,jc_ack,&slot)!=JG_DONE)\n        v8c_retain(&controller,178);"
    if marker not in source:
        return source
    source = edit(source, marker, marker + """
    printf("LEASE,%u,%u,%u,%u,%u\\n",rh.phase,mr_wave.layer,slot,id,keep);
""")
    if not fault:
        return source
    marker = "static uint32_t expected_lba, sd_bytes, pi_bytes;"
    source = edit(source, marker, marker + "\nstatic bool inject_replacement;")
    marker = "    if (inject_pi && mr_wave.next%28==27 && src!=V8C_CART) fault=PI_ERROR;"
    source = edit(source, marker, marker + """
    if (inject_replacement && mr_wave.next%28==27 && src!=V8C_CART) {
        unsigned expert=mr_wave.batch[mr_wave.next/28];
        unsigned local=mr_wave.slot_by_expert[expert];
        if (local<mr_wave.count && mr_wave.prior[local]<MR_EMPTY &&
            mr_wave.prior[local]!=expert) fault=PI_ERROR;
    }""")
    marker = '    puts("SD_SUCCESS");'
    return edit(source, marker, marker + """
    reset_mock(NORMAL);
    assert(!v8_image_c_begin(&controller));
    inject_replacement=true;
    if (!setjmp(retained)) {
        for (unsigned phase=1;phase<=sizeof trace_count/sizeof trace_count[0];phase++) {
            rh.phase=phase;
            mr_layers=0;
            for (unsigned layer=0;layer<12;layer++) wave(phase,layer);
        }
        assert(false);
    }
    unsigned expert=mr_wave.batch[mr_wave.next/28];
    unsigned local=mr_wave.slot_by_expert[expert];
    assert(lock && !controller.quiesced && mr_wave.active && local<mr_wave.count);
    assert(mr_wave.prior[local]<MR_EMPTY && mr_wave.prior[local]!=expert);
    assert(mr_ready[mr_wave.slot+local]==MR_EMPTY);
    assert(mr_wave.joined[local]==(MR_COMPLETE>>1));
    puts("replacement final PI fault retained custody and did not publish the new identity");
    return 0;""")


def identities(log):
    return [(row.split(",")[1], row.split(",")[3]) for row in lines(log, "PI,")]


def prove_lifetimes(log, slots):
    partial = {}
    evicted, occupied = set(), set()
    for row in log.splitlines():
        kind,*parts = row.split(",")
        if kind=="LEASE":
            _,_,slot,_,keep = map(int,parts)
            sd,pi = partial.get(slot,(0,0))
            if keep:
                assert sd==pi==28
                partial.pop(slot)
                occupied.add(slot)
                evicted.discard(slot)
            else:
                assert (sd,pi)==(0,0) and slot not in evicted
                evicted.add(slot)
        elif kind in ("SD","PI"):
            _,cart,_ = parts
            addr = int(cart,16)
            slot = next((i for i,(base,size) in enumerate(slots) if base<=addr<base+size),None)
            if slot is None:
                continue
            sd,pi = partial.get(slot,(0,0))
            if kind=="SD":
                base = slots[slot][0]
                if sd==0 and slot in occupied:
                    assert slot in evicted and addr==base
                partial[slot] = (sd+1,pi)
            elif sd:
                assert pi<sd
                partial[slot] = (sd,pi+1)
        elif kind=="CLOCK":
            assert not partial and not evicted


def check_carry(log, fixed, placement, phases, base):
    slots, starts = placement
    tag = "TBJP" if fixed else "TBJC"
    got = lines(log, tag+",WAVE,")
    assert len(got)==phases*12
    assert lines(log, "HOST,PLACE,")==lines(base, "HOST,PLACE,")
    leases, hits, replacements = [], [[0,0] for _ in range(phases)], 0
    prior_by_layer={}
    sd = {tuple(row.split(",")[1:]) for row in lines(log,"SD,")}
    pi = iter(row.split(",")[1:] for row in lines(log,"PI,"))
    for ordinal, (row, ref) in enumerate(zip(got,lines(base,"TBJP,WAVE,"),strict=True)):
        fields = dict(part.split("=") for part in row.split(",")[2:])
        phase, layer = divmod(ordinal,12)
        assert (int(fields["i"]),int(fields["l"]))==(phase+1,layer)
        fan = fields["fan"]
        assert fan==ref.split("fan=",1)[1]
        prior, new = fields["prior"], fields["next"]
        assert prior==prior_by_layer.get(layer,"o"*len(prior))
        if phase==0 or fixed:
            assert row[4:]==ref[4:]
        prior_by_layer[layer]=new
        width = starts[layer+1]-starts[layer]
        assert int(fields["q"])==width
        expected_count = sum(mark!="0" for mark in fan)*28
        entries = [next(pi) for _ in range(expected_count)]
        evict, keep={},[]
        for local in range(width):
            old, current = prior[local],new[local]
            slot = starts[layer]+local
            addr, size = slots[slot]
            if old!=current:
                assert current!="o" and fan[DIGITS.index(current)]!="0"
                if old!="o":
                    assert fan[DIGITS.index(old)]=="0"
                    evict[DIGITS.index(current)]=(phase+1,layer,slot,DIGITS.index(old),0)
                    replacements+=1
                keep.append((phase+1,layer,slot,DIGITS.index(current),1))
            read = [item for item in entries if addr<=int(item[1],16)<addr+size]
            wanted = current!="o" and fan[DIGITS.index(current)]!="0"
            assert len(read)==28*int(wanted)
            if read:
                assert int(read[0][1],16)==addr
                assert sum(int(n) for _,_,n in read)==size
                # A hit identity must come from this slot's earlier completed
                # wave. Only fills post SD at this slot in the current wave;
                # exact current registry order is checked by the C mock.
                if current==old:
                    hits[phase][0]+=28
                    hits[phase][1]+=size
                else:
                    assert all((lba,cart,str(int(n)//512)) in sd for lba,cart,n in read)
        for lba, address, _ in entries:
            addr = int(address,16)
            for expert, lease in tuple(evict.items()):
                if slots[lease[2]][0]==addr:
                    leases.append(evict.pop(expert))
        assert not evict
        leases.extend(keep)
    assert next(pi,None) is None
    if not fixed:
        assert numbers(log,"LEASE,")==leases
        prove_lifetimes(log, slots)
    io = numbers(log,"IO,")
    assert [row[7:9] for row in io]==[tuple(pair) for pair in hits]
    return replacements, io


def summarize(name, label, log, replacements, io):
    clock = numbers(log,"CLOCK,")
    elapsed = [row[1] for row in clock]
    print(name,label,"prefill",elapsed[0],"first",elapsed[1],
          "slowest phase",1+elapsed.index(max(elapsed[1:]),1),
          "slowest",max(elapsed[1:]),"mean",round(mean(elapsed[1:]),1),
          "through STOP",sum(elapsed),"replacements",replacements,
          "sd_calls",sum(row[1] for row in io),"sd_bytes",sum(row[2] for row in io),
          "pi_bytes",sum(row[4] for row in io))
    for clocks, costs in zip(clock,io,strict=True):
        print(name,label,"phase clock",clocks,"IO",costs)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    guest.options(parser)
    for name in ("primary","alternate","b18-routes","b18-score","b10-routes","b10-score"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    if not args.placement or not args.carry_actions:
        parser.error("comparison requires --placement and --carry-actions")
    cfg=guest.configuration(args)
    unit=guest.build.HERE/"native.c"
    source=guest.build.source(unit)
    for name,feed,phases in (("b18",ahead.feed(args.b18_routes,args.b18_score)[1],4),
                             ("b10",*b10(args.b10_routes,args.b10_score))):
        native=guest.variant(unit,source,**dict(cfg,replay_phases=phases))
        reference=emitted_sd(native,feed,phases,fault=name=="b18",instrument=instrument)
        if name=="b18":
            assert "joint SD fault kept pending and current consumer" in reference
        reference=reference.split("SD_SUCCESS",1)[0]
        io,_=check(reference,cfg["placement"],phases)
        summarize(name,"fixed",reference,0,io)
        for label,policy in (("primary",args.primary),("alternate",args.alternate)):
            candidate=carry.apply(native,carry.load(policy,args.carry_actions))
            log=emitted_sd(candidate,feed,phases,fault=False,instrument=instrument).split("SD_SUCCESS",1)[0]
            assert identities(reference)==identities(log)
            a,b=lines(reference,"PI,"),lines(log,"PI,")
            first=next(((x,y) for x,y in zip(a,b,strict=True) if x!=y),None)
            replacements,io=check_carry(log,False,cfg["placement"],phases,reference)
            assert bool(replacements)==bool(first)
            if first:
                print(name,label,"first changed read",*first)
                if name=="b18" and label=="alternate":
                    witness=emitted_sd(candidate,feed,phases,fault=True,
                                       instrument=lambda src:instrument(src,fault=True))
                    fault_marker="replacement final PI fault retained custody and did not publish the new identity"
                    assert fault_marker in witness
                    print(name,label,fault_marker)
            summarize(name,label,log,replacements,io)


if __name__=="__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
