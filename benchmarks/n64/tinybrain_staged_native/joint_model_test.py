"""Replay a checked Flow layer and the emitted ordinary V8 reader with jg_run."""

import argparse
import json
from collections import Counter
from copy import copy
from pathlib import Path
from unittest.mock import patch

import joint_guest_build as builder
import joint_guest_test as guest
import joint_model_bounds as bounds
import joint_pages_test as pages_test

HERE = Path(__file__).resolve().parent


def c_array(kind, name, rows):
    return f"static const {kind} {name}[] = {{\n    "+",\n    ".join(rows)+"\n};\n"


def n1_binding(name, binding, rows):
    assert [tuple(row) for row in binding["actions"]]==rows
    domain = bounds.shape(rows)
    fragments = binding["fragments"]
    consumers = binding["consumers"]
    assert len(fragments)==domain.requests and len(consumers)==len(set(consumers))
    text = []
    for key, needed in (("cart",domain.carts),("rdram",domain.rams)):
        windows = binding["grants"][key]
        assert len(windows)>=needed
        assert all(0<=lo<hi<=0xffffffff for lo,hi in windows)
        text.append(c_array("struct model_range",name+"_"+key,
                            [f"{{{lo},{hi}}}" for lo,hi in windows]))
    pool = binding["pool"]
    assert all(0<=lo<hi<=0xffffffff for lo,hi in pool)
    assert all(a[1]<=b[0] for a,b in zip(pool,pool[1:]))
    assert all(any(p<=lo<hi<=q for p,q in pool) for lo,hi in binding["grants"]["rdram"])
    assert len({d["id"] for d in fragments})==len(fragments)
    users = {user:[] for user in consumers}
    fragment_rows = []
    by_load = {}
    for i,row in enumerate(fragments):
        load,source,address,size,offset,cart,ram = (row[k] for k in
            ("load","source","address","bytes","offset","cart","ram"))
        assert row["request"]==i and 0<=load<=65535 and 0<=cart<domain.carts and 0<=ram<domain.rams
        assert size>0 and 0<=source<source+size<=0xffffffff and 0<=address<address+size<=0xffffffff
        assert offset>=0 and row["users"] and len(row["users"])==len(set(row["users"]))
        for user in row["users"]:
            users[user].append(i)
        prev = by_load.setdefault(load,(row["object"],address,0))
        assert prev==(row["object"],address-offset,offset), ("fragment order",row)
        by_load[load] = (row["object"],address-offset,offset+size)
        fragment_rows.append(f"{{{json.dumps(row['id'])},{source},{address},{size},"
                             f"{offset},{load},{cart},{ram}}}")
    text.append(c_array("struct model_fragment",name+"_frags",fragment_rows))
    user_rows = []
    for i,(user, inputs) in enumerate(users.items()):
        assert inputs
        field = name+"_use"+str(i)
        text.append(c_array("uint16_t",field,list(map(str,inputs))))
        user_rows.append(f"{{{json.dumps(user)},{field},{len(inputs)}}}")
    text.append(c_array("struct model_user",name+"_users",user_rows))
    text.append(f"""static const struct model_case {name}_model = {{
    {json.dumps(name)}, {name}, sizeof({name})/sizeof(*{name}),
    {name}_frags, {name}_users, {len(consumers)}, {name}_cart, {name}_rdram,
    {domain.requests}, {domain.carts}, {domain.rams}
}};
""")
    return "".join(text)


def n1_test(args):
    model = json.loads(args.model_witness.read_text())
    tick = json.loads(args.model_tick.read_text())
    arrays = args.model_actions.read_text()
    tables = bounds.action_tables(arrays)
    serial,early,tight = names = ("jg_n1_serial","jg_n1_early","jg_n1_tight")
    dispatch = (guest.build.HERE/"joint_guest_consumer.h").read_text()
    dispatch = dispatch.replace('#include "joint_guest.h"',args.abi.read_text())
    fixture = (HERE/"joint_model_host.inc").read_text()
    symbols = "".join(n1_binding(name,model[name],tables[name]) for name in names)
    main = "int main(void) {\n"+"".join(f"    model_run(&{name}_model,0);\n" for name in names)
    main += f"    model_run(&{early}_model,1);\n    model_run(&{early}_model,2);\n}}\n"
    result = guest.compile_run("#include <assert.h>\n#include <stdio.h>\n"+
                               dispatch+fixture+arrays+symbols+main)
    (args.log_dir/"joint_model_n1_host.log").write_text(result)
    drained = {r[1]:r[2:] for line in result.splitlines()
               if (r:=line.split(","))[0]=="HANDBACK"}
    assert len(drained)==3 and drained[serial][:-1]==drained[early][:-1]==drained[tight][:-1]
    assert int(drained[serial][-1])==0 and int(drained[early][-1])>int(drained[tight][-1])
    traces = {name:[(r[0],*r[2:]) for line in result.splitlines() if
                     (r:=line.split(","))[1]==name and r[0] in ("PI","JOIN_RESTORE","USER")]
              for name in names}
    for kind,cols in (("PI",(1,2,3,4,5,7)),("USER",(1,)),("JOIN_RESTORE",(1,))):
        keys = lambda stream: [tuple(r[c] for c in cols) for r in stream if r[0]==kind]
        assert keys(traces[serial])==keys(traces[early])==keys(traces[tight]), kind
    dests = lambda seq: [r[6] for r in seq if r[0]=="PI"]
    assert dests(traces[serial])==dests(traces[tight])
    assert dests(traces[early])!=dests(traces[tight])
    for name,row in drained.items():
        plan = tick[name.removeprefix("jg_n1_")]
        bound = model[name]
        assert plan["ticks"]==bound["ticks"]
        assert Counter(r["source"] for r in plan["handback"])==Counter(
            f["source"] for f in bound["fragments"])
        assert all(r["ready"] and r["lease"] for r in plan["handback"])
        intervals = plan["intervals"]
        pi = [intervals[f["id"]+".pi_issue"] for f in bound["fragments"]]
        modeled = sum(any(lo<intervals[u][1] and intervals[u][0]<hi for lo,hi in pi)
                      for u in bound["consumers"])
        assert modeled==int(row[-1])
        print(name,"verified Tick makespan",plan["ticks"])
        print(name, "PI, bytes, users, checksum, users with PI pending",*row)
    print(*(line for line in result.splitlines() if line.startswith("RETAIN,")),sep="\n")


class Emitted(Exception):
    """Exit the real builder after its source stage, before any SDK call."""


def production_native(args, arm):
    unit = guest.build.HERE/"native.c"
    captured = []
    configured = copy(args)
    configured.model_bounds = True
    configured.pages_arm = arm
    configured.output = Path(builder.head.down.ahead.BASE)/"joint-model-host-only"

    def emit(*, mixed, adapt):
        assert mixed
        captured.append(adapt(unit, guest.build.source(unit)))
        raise Emitted

    run = builder.main
    path = Path(builder.__file__)
    if "--model-bounds" not in path.read_text():
        code = pages_test.overlay(path,HERE/"joint_model_hooks.patch")
        namespace = dict(__file__=str(path),__name__="joint_model_host_entry")
        exec(compile(code,str(path),"exec"),namespace)
        run = namespace["main"]
    with patch.object(argparse.ArgumentParser,"parse_args",return_value=configured):
        with patch.object(guest.build,"build",side_effect=emit):
            try:
                run()
            except Emitted:
                pass
    assert len(captured)==1
    return captured[0]


def v8_test(args):
    cfg = guest.configuration(args)
    units = guest.build.HERE/"native.c", guest.build.CORE/"tinybrain.c"
    data = [guest.variant(unit,guest.build.source(unit),**cfg) for unit in units]
    _, feed = guest.ahead.feed(args.routes,args.score)
    original = guest.emitted_sd(data[0],feed)
    bound = guest.emitted_sd(bounds.bind_v8(units[0],data[0]),feed)
    assert original==bound
    assert guest.emitted_head(*data)==guest.emitted_head(bounds.bind_v8(units[0],data[0]),data[1])
    print("V8 ordinary SD and head controls match prior output and retained-fault tests")

    logs = {}
    for arm in ("control","early"):
        emitted = production_native(args,arm)
        log = guest.emitted_sd(emitted,feed,fault=False,
            instrument=lambda data: pages_test.instrument(data,failure="pi" if arm=="early" else None))
        (args.log_dir/f"joint_model_v8_{arm}_host.log").write_text(log)
        logs[arm] = log.partition("SD_SUCCESS")[0]
        if arm=="early":
            assert "FAULT held current and pending successor through failed PI" in log

    control,early = logs.values()
    rows = lambda log,prefix: [r for r in log.splitlines() if r.startswith(prefix)]
    for prefix in ("SD,","PI,","IO,","HOST,JOINT,"):
        assert rows(control,prefix) and rows(control,prefix)==rows(early,prefix), prefix
    counts = []
    for log in logs.values():
        counts.append([sum(int(s.split(",")[-1]) for s in rows(log,f"EDGE,{phase},"))
                       for phase in range(1,5)])
    assert counts[0]==[0]*4 and all(counts[1])
    print("V8 bound ordinary page actions, SD / PI",len(rows(control,"SD,")),len(rows(control,"PI,")),
          "post-before-PI",counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    guest.options(parser)
    for name in ("model-actions","model-witness","model-tick","log-dir"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("routes",type=Path)
    parser.add_argument("score",type=Path)
    args = parser.parse_args()
    v8_test(args)
    n1_test(args)


if __name__=="__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
