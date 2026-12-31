"""Assemble a fixed-order prompt workload for the whole-token planner.

Input waves name packet releases and read dependencies. CPU jobs name machine
costs. Nothing in the assembler depends on the model or prompt dimensions.
"""
from bisect import bisect_left
from collections import defaultdict
from graphlib import TopologicalSorter

from prices import priced_banks


class Program:
    def __init__(self):
        self.rows = {}
        self.lanes = defaultdict(list)

    def add(self, name, resource, after=(), after_start=(), **work):
        if name in self.rows:
            raise ValueError(f"duplicate job {name}")
        self.rows[name] = dict(id=name, resource=resource, after=list(after),
                               after_start=list(after_start), **work)
        if resource != "fence":
            self.lanes[resource].append(name)
        return name

    def ordered(self):
        order = TopologicalSorter()
        previous = {b:a for lane in self.lanes.values() for a,b in zip(lane,lane[1:])}
        for name,row in self.rows.items():
            edges = [*row["after"], *row["after_start"], *row.get("bank_pi_from", ())]
            if name in previous:
                edges.append(previous[name])
            order.add(name,*edges)
        return [self.rows[name] for name in order.static_order()]

    def insert(self, prefix, rows, after=(), gates=None):
        gates = gates or {}
        added = []
        for row in rows:
            local = row["id"]
            name = f"{prefix}/{local}"
            required = [*(f"{prefix}/{x}" for x in row["after"]), *after]
            started = [f"{prefix}/{x}" for x in row["after_start"]]
            work = {key:value for key,value in row.items() if key not in
                    {"id","resource","after","after_start","source_cost","history_rows","input_packet"}}
            if local in gates:
                work["reads"] = [gates[local]]
            source = row.get("source_cost")
            if source is not None:
                work.pop("work_us", None)
                work["host_cost"] = source
            if "history_rows" in row:
                work.pop("work_us")
                base = self.add(name+"/fixed", "CPU", required, started, host_cost="softmax_fixed")
                required, started = [base], []
                work.update(host_cost="softmax_history_row", calls=row["history_rows"])
            if row["resource"] == "SD":
                work["sd_class"] = "isolated"
            elif row["resource"] == "PI":
                work["pi_class"] = "direct-polled"
            added.append(self.add(name,row["resource"], required, started, **work))
        return self.add(prefix+"/done","fence",[*added,*after])


def stage(name, phase, program, pre_cpu=0):
    return dict(op=name, phase=phase, pre_cpu=pre_cpu, pre_rsp=0,
                blocks=[], program=program.ordered())


def wave_program(wave, previous_sector, lead):
    prog = Program()
    packets = wave["packets"]
    bank_class = wave.get("bank_class")
    pre = []
    for i,rows in enumerate(wave.get("prefix_jobs", ())):
        pre = [prog.insert(f"prefix{i}", rows, pre)]
    if wave["pre_cpu"] or wave["pre_rsp"]:
        ready = prog.add("pre_host","CPU",pre,work_us=wave["pre_cpu"])
        pre = [prog.add("pre_signal","RSP",[ready],work_us=wave["pre_rsp"])]

    prefix_read = []
    if bank_class:
        latest = 0
        for packet in packets:
            latest = max(latest, packet["read"])
            prefix_read.append(latest)
    for i,read in enumerate(wave["reads"],1):
        addr,sectors,release = (read[k] for k in ("sector","sectors","after_pi"))
        deps = [f"arrival{release-1}"] if release else []
        gate = prog.add(f"post{i}", "fence", deps+pre if not wave["hold"] else deps)
        gap = None if previous_sector is None else abs(addr-previous_sector)
        device = dict(bytes=sectors*512, starts=1, sd_class="short" if gap and gap<=wave["short_skip_sectors"] else "default",
                      jumps=int(gap is None or gap!=0))
        if i>1 and gap==0 and min(sectors,wave["reads"][i-2]["sectors"])>1:
            device.update(join_after=f"sd{i-1}", posted=gate, join_lead_us=lead)
        if bank_class:
            if sectors <= 0:
                raise ValueError("bank-priced SD reads require a positive sector count")
            # A read may overlap only the earlier PI commands it does not
            # feed. These are graph evaluation dependencies, not start gates.
            limit = bisect_left(prefix_read, i)
            overlaps = [f"pi{j}" for j in range(release, limit) if packets[j]["transfer"]]
            device.update(cart_address=read["cart_address"], bank_pi_from=overlaps,
                          bank_class=bank_class)
        prog.add(f"sd{i}","SD",[gate],**device)
        previous_sector = addr+sectors

    # Declare release edges first by name. Topological ordering resolves them
    # after the packet programs have supplied their last use.
    for i,packet in enumerate(packets):
        deps = [] if wave["hold"] else list(pre)
        if packet["read"]:
            deps.append(f"sd{packet['read']}")
        if packet["release"]:
            deps.append(f"release{packet['release']-1}")
        if packet["transfer"]:
            bank_fields = {"cart_address":packet["cart_address"]} if bank_class else {}
            last = prog.add(f"pi{i}","PI",deps,bytes=packet["bytes"],starts=1,
                            pi_class="default",**bank_fields)
            deps = [last]
        prog.add(f"arrival{i}","fence",deps,produces=[f"weights{i}"])

    if wave.get("stream_program"):
        if wave["hold"] or any(packet.get("program") or packet["cpu"] for packet in packets):
            raise ValueError("stream program owns its packet work")
        rows = wave["stream_program"]
        inputs = {row["id"]:row["input_packet"] for row in rows if "input_packet" in row}
        if set(inputs.values()) != set(range(len(packets))):
            raise ValueError("stream program needs a consumer for every packet")
        releases = wave["stream_releases"]
        if len(releases) != len(packets) or set(releases) - {row["id"] for row in rows}:
            raise ValueError("stream program needs one valid last use per packet")
        gates = {name:f"weights{i}" for name,i in inputs.items()}
        prog.insert("stream",rows,pre,gates)
        if "stream_posts" in wave:
            posts = wave["stream_posts"]
            if len(posts) != len(wave["reads"]) or set(posts) - {row["id"] for row in rows}:
                raise ValueError("stream program needs one valid post per read")
            for i,issue in enumerate(posts,1):
                prog.rows[f"post{i}"]["after"].append(f"stream/{issue}")
        for name,i in inputs.items():
            prog.rows[f"stream/{name}"]["after"].append(f"arrival{i}")
        for i,last in enumerate(releases):
            prog.add(f"release{i}","fence",[f"stream/{last}"])
    elif wave["hold"] and wave.get("held_program"):
        rows = wave["held_program"]
        inputs = {row["id"]:row["input_packet"] for row in rows if "input_packet" in row}
        if set(inputs.values()) != set(range(len(packets))):
            raise ValueError("held program needs a consumer for every packet")
        gates = {name:f"weights{i}" for name,i in inputs.items()}
        # Program inputs are pending PI results rather than externally
        # available values. Pair the named edges with explicit topo edges.
        done = prog.insert("held",rows,pre,gates)
        for name,value in gates.items():
            prog.rows[f"held/{name}"]["after"].append(f"arrival{value.removeprefix('weights')}")
        for i in range(len(packets)):
            prog.add(f"release{i}","fence",[done])
    elif wave["hold"]:
        stage_gate = list(pre)
        for i,packet in enumerate(packets):
            issue = prog.add(f"hold{i}","RSP",stage_gate+[f"arrival{i}"],
                             work_us=packet["first_use"], reads=[f"weights{i}"])
            stage_gate = [issue]
        tail = prog.add("held_tail","RSP",stage_gate,work_us=sum(
            max(0,packet["rsp"]-packet["first_use"]) for packet in packets))
        done = prog.add("held_cpu","CPU",[tail],work_us=sum(packet["cpu"] for packet in packets))
        for i in range(len(packets)):
            prog.add(f"release{i}","fence",[done])
    else:
        for i,packet in enumerate(packets):
            ready = [f"arrival{i}"] + ([f"release{i-1}"] if i else [])
            if packet.get("program"):
                done = prog.insert(f"packet{i}",packet["program"],ready)
                # Publish a usable buffer to the first consumer of its data.
                first = prog.rows[f"packet{i}/{packet['program'][0]['id']}"]
                first["reads"] = [f"weights{i}"]
            else:
                done = prog.add(f"rsp{i}","RSP",ready,work_us=packet["rsp"],reads=[f"weights{i}"])
            done = prog.add(f"host{i}","CPU",[done],work_us=packet["cpu"])
            prog.add(f"release{i}","fence",[done])
    return stage(wave["name"],wave["phase"],prog,wave.get("stage_setup",0)),previous_sector


def expand_prompt(workload, machine):
    """Expand a fixed-layout prompt's packet releases and per-call host jobs."""
    if "prompt_waves" not in workload:
        return workload
    if workload.get("stages") or not workload.get("score_once"):
        raise ValueError("prompt_waves requires a one-shot workload with no separate stages")
    stages = []
    sector = None
    for wave in workload["prompt_waves"]:
        part,sector = wave_program(wave,sector,machine["sd"]["join_lead_us"])
        part["program"] = [priced_banks(job,machine) if "bank_class" in job else job
                           for job in part["program"]]
        stages.append(part)
    result = dict(workload,stages=stages,layout_basis="fixed-program")
    del result["prompt_waves"]
    return result
