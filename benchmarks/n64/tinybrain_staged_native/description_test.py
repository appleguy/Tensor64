"""Test deployed V8 geometry, scheduled packet offsets and ordinary host receipts."""
from dataclasses import replace
from pathlib import Path
import json
import sys

import description_v8 as desc
import joint_placement_v8 as placement
import joint_v8 as v8
from codesign.tick_e2e import joint_guest as j


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("invalid binding accepted")


def issue(wave):
    result, _, _ = j.plan(wave, refine=False)
    actions = j.emit(wave, result)
    replay = replace(wave.model, graph=result.graph, event_prices=result.event_prices,
                     bindings={**wave.model.bindings, **result.bindings})
    assert replay.replay(witness=result.witness)["makespan_ticks"] == result.result.makespan
    placed = {p.id:p for p in result.reservations}
    issued = []
    for i, op, c, d in actions:
        if op not in ("SD_ISSUE", "PI_ISSUE"):
            continue
        t = result.transfers[i]
        a, b = placed[t.cart].address, t.band
        assert a == wave.grants["cart"].windows[c][0]
        assert placed[t.ram].address == wave.grants["rdram"].windows[d][0]
        issued.append((op[:2], b.lba, a, b.sd_sectors if op=="SD_ISSUE" else b.pi_bytes))
    return issued, actions, result.next_carry


def run_actions(doc, directory, slot, waves):
    """Execute these exact emitted rows with the existing C cursor and reader lookup."""
    import os
    import subprocess
    import tempfile
    import joint_description_v8 as reader
    code = ['#include "joint_guest_consumer.h"\n#include <assert.h>\n#include <stdio.h>\n',
            reader.bind("/* MR_DESCRIPTION_BINDING */", doc),
            r"""
struct check { unsigned layer, expert, first, base; const unsigned *windows; };
static int step(void *ctx, const struct jg_action *a) {
    const struct check *q=ctx;
    struct mrd_transfer t;
    assert(mrd_lookup(q->layer,q->expert,q->first+a->request,&t));
    assert(q->windows[a->cart]==q->base+t.offset);
    if (a->opcode==JG_SD_ISSUE || a->opcode==JG_PI_ISSUE)
        printf("%s %u %u %u\n",a->opcode==JG_SD_ISSUE?"SD":"PI",
               t.lba,q->windows[a->cart],a->opcode==JG_SD_ISSUE?t.sectors:t.padded);
    return JG_DONE;
}
int main(void) {
    struct jg_cursor c;
    struct jg_ram ram[1];
"""]
    first = 0
    for index, (w, rows) in enumerate(waves):
        n = len(w.requests)
        key = w.requests[0].band
        k = "d" if key.role=="down" else "g"
        name = f"actions{index}"
        if not w.carry:
            spans = ",".join(str(lo) for lo,hi in w.grants["cart"].windows)
            code.append(f"""
    struct jg_cart slots{k}[{n}]={{0}};
    const unsigned windows{k}[]={{{spans}}};
    struct check probe{k}={{{key.layer},{key.expert},{first},{slot[0]},windows{k}}};
""")
            first += n
        code.append(j.array(name,rows))
        code.append(f"""
    jg_init(&c,{n},slots{k},{n},ram,1);
    assert(jg_run(&c,{name},{len(rows)},step,&probe{k})==JG_DONE);
    for (unsigned i=0;i<{n};i++) assert(slots{k}[i].retained && slots{k}[i].released);
""")
    code.append("return 0;}")
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        binary = Path(tmp).resolve() / "probe"
        subprocess.run(["cc","-std=c11","-Wall","-Wextra","-Werror",
                        "-I"+str(Path(v8.__file__).parent),"-x","c","-","-o",str(binary)],
                       input="\n".join(code),text=True,check=True,
                       env={**os.environ,"TMPDIR":str(binary.parent)})
        return [(k,int(l),int(a),int(n)) for k,l,a,n in
                (row.split() for row in subprocess.check_output([binary],text=True).splitlines())]


def solve(doc, layer, slot, expert, directory):
    base, size = slot
    events, ops, hot, waves = [], [], [], []
    for down in (False, True):
        def bind(who, end):
            return v8.retained(layer,who,down,"down" if down else "gate-up",
                               description=doc,slot=slot,cart=v8.grant([(base,end)]),
                               ram=v8.grant(v8.RAM[:1]))
        reject(lambda:bind(expert,base+size-1))
        reject(lambda:bind(doc["experts"],base+size))
        w = bind(expert,base+size)
        rows, actions, carry = issue(w)
        assert len(rows) == 2*len(w.requests) and len(carry) == len(w.requests)
        events.extend(rows)
        ops.extend(actions)
        hot.append((w, carry))
        waves.append((w,actions))
    # At this cut both halves are complete. Only the test provides success receipts.
    for w, carry in hot:
        reject(lambda:j.plan(replace(w, carry=carry[:-1]), refine=False))
        warm = replace(w, carry=carry)
        rows, actions, _ = issue(warm)
        waves.append((warm,actions))
        assert all(r[0]=="PI" for r in rows) and len(rows)==len(carry)
        events.extend(rows)
        ops.extend(actions)
    assert events==run_actions(doc,directory,slot,waves)
    return events, ops, hot


def read_log(path):
    rows = []
    complete, marker, _ = path.read_text().partition("SD_SUCCESS")
    assert marker
    for line in complete.splitlines():
        if line.startswith(("SD,", "PI,")):
            op, lba, address, n = line.split(",")
            rows.append((op, int(lba), int(address,16), int(n)))
    return rows


def test(timed, directory, logs):
    lookup = desc.manifest_entries(desc.deployed_lookup())
    deployed, split = [desc.load_description(directory/name,lookup) for name in
                       ("description_v8.json","description_v8_split.json")]
    for field in ("offset","role"):
        bad = desc.project(lookup)
        bad["expert_layers"][0]["packets"][1][field] = 0 if field=="offset" else "gate"
        reject(lambda:desc.validate(bad, lookup))
    bad = desc.project(lookup)
    bad["head"][-1]["padded_bytes"] += 512
    reject(lambda:desc.validate(bad,lookup))
    layers = v8.descriptors(timed)
    n = 0
    for layer in layers:
        for _,batch in v8.batches(layer[2]):
            p, q = [desc.expert_packets(doc,batch) for doc in (deployed,split)]
            assert [x.band for x in p]==[x.band for x in q]
            n += len(p)
    print("Lookup entries", len(lookup), "observed first-decode bands", n)
    # A single observed resident hit from the previous fixed control.
    # Do not choose a prefill set from decode. Replay its known packet identity
    # on a cold grant and then a warm grant to check the address bindings.
    slots, starts = placement.load(directory/"placement.json")
    layer = layers[10]
    expert, batch = next(v8.batches(layer[2]))
    assert expert == 6
    slot = slots[starts[10]]
    original, alternate = [solve(doc,layer,slot,expert,directory) for doc in (deployed,split)]
    # The image and absolute slots are identical. Carry for moved subranges is stale.
    old_carry = original[2][0][1]
    changed_wave = alternate[2][0][0]
    reject(lambda:j.plan(replace(changed_wave,carry=old_carry),refine=False))
    a, b = original[0], alternate[0]
    assert [(k,l,n) for k,l,_,n in a] == [(k,l,n) for k,l,_,n in b]
    assert [(i,op,d) for i,op,_,d in original[1]] == [(i,op,d) for i,op,_,d in alternate[1]]
    assert original[1]!=alternate[1]
    changed = [(x,y) for x,y in zip(a,b) if x!=y]
    print("L10 E6 cold+warm",len(a),"issued,",len(changed),"changed destinations/sources",changed[0])
    lbas = {r.band.lba for r in batch}
    all_rows = []
    for label, events in (("deployed",a), ("split",b)):
        rows = read_log(logs/f"v8_{label}.log")
        assert [r for r in rows if r[1] in lbas] == events
        all_rows.append(rows)
    assert all_rows[0] == read_log(logs/"v8_incumbent.log")
    serial = read_log(logs/"v8_serial.log")
    # Early SD intentionally crosses PI. Compare serial and early within each rail.
    for op in ("SD","PI"):
        assert [r for r in all_rows[0] if r[0]==op] == [r for r in serial if r[0]==op]
    assert "FAULT held current and pending successor" in (logs/"v8_split.log").read_text()
    assert "FAULT retained joined and pending pages" in (logs/"v8_split_fold.log").read_text()
    assert [(k,l,n) for k,l,_,n in all_rows[0]] == [(k,l,n) for k,l,_,n in all_rows[1]]
    for label in ("SD","PI"):
        rows = [(x,y) for x,y in zip(*all_rows) if x[0]==label]
        print(label, len(rows), "bytes", sum(x[3] for x,y in rows)*
              (deployed["sector_bytes"] if label=="SD" else 1), "moved", sum(x!=y for x,y in rows))


if __name__=="__main__":
    test(*map(Path,sys.argv[1:]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
