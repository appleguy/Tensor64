"""Extract the two real job 98 gate/up command orders for the HCG guest."""
import json
import sys
from pathlib import Path
from types import ModuleType


def evaluate(data,workers,check):
    name="codesign.event_sim.haidass_gate_sweep"
    sweep=sys.modules[name]=ModuleType(name)
    sweep.__package__="codesign.event_sim"
    exec(compile(data["sweep_source"],"<sweep>","exec"),vars(sweep))
    sweep.initialize(data)
    a,h=sweep.A,sweep.H
    j=next(v for v in data["jobs"] if v["id"]==98)
    args=h.job_args(j)
    lower=h.S.lower(*args[:5],args[6])
    paid=a.R.observe(j,lower,"held_hpn")
    paired=a.baseline(j,"held_hpn",lower,paid,"d")
    table=h.S.MAP["held"]
    result=dict(rows=table["row_addresses"][:4],extra=table["fixed_prefix"][:5],
                panels=data["producer"]["panels"],groups=j["groups"])
    for label,ref in (("c",paid),("d",paired)):
        marks=ref["marks"]
        order=[]
        for m in sorted(marks.values(),key=lambda ev:ev.start):
            if m.end==m.start or not ("op:14." in m.name or "op:16." in m.name):continue
            if "op:16." in m.name and "pi" not in m.resources:continue
            if m.name.endswith(".projected"):continue
            entry=dict(name=m.name,start=m.start,end=m.end,resource=m.resources)
            if m.resources==("pi",):
                x=h.R.pi_extent(h.srcs["held"],m.name,marks)
                entry.update(cart=x["cart"],dest=x["dest"],size=x["size"])
            order.append(entry)
        start=min(row["start"] for row in order if row["name"].endswith(".rsp"))
        end=marks["op:14.14.rsp"].end
        extra=[dict(name=m.name,start=m.start,end=m.end) for m in marks.values()
               if m.start>=start and m.end<=end and m.end>m.start and "cpu" in m.resources
               and "op:14." not in m.name and "op:16." not in m.name]
        ticks=sum(v["end"]-v["start"] for v in extra)
        total=sum(v["end"]-v["start"] for v in order if "cpu" in v["resource"] and v["start"]>=start)
        assert total+ticks==end-start
        result[label]=dict(order=order,excluded=extra,elapsed=end-start,charged=total)
    # Extract this matrix only. The guest omits the three SD posts and
    # checks in this scheduled interval. Reference only CPU reservations
    # belonging to this gate, including the next matrix's PI launches.
    class Matrix(sweep.Binding):
        def validate(self,job,ref,plan,marks,counts):
            super().validate(job,ref,plan,marks,counts)
            commands=[m for m in marks.values() if "op:14." in m.name and m.name.endswith(".rsp")
                      and "cpu" in m.resources and m.start<m.end]
            start=min(m.start for m in commands)
            end=marks["op:14.14.rsp"].end
            live=[m for m in marks.values() if start<=m.start<m.end<=end and "cpu" in m.resources]
            excluded=[m for m in live if m.name.startswith("refill.")]
            assert len(excluded)==6 and sum(m.end-m.start for m in excluded)==1689
            assert sum(m.end-m.start for m in live)==end-start
            assert sum(".launch." in m.name for m in live)==19
            assert all("op:14." in m.name or "op:16." in m.name or m in excluded for m in live)
            self.interval=end-start-1689

    result["projection"]={}
    for kind in ("d","p"):
        ref=sweep.prepare(j,"held_hpn",lower,paid,kind)
        ref["tail_names"]=[key for key,(op,_,_) in lower[2].items() if op=="op:14.14.rsp"]
        assert len(ref["tail_names"])==6
        for tag,mode,*args in sweep.CASES[kind]:
            if tag not in ("d_direct","d_carry","p_direct","pair_mid","pair_drain","pair_idle"):continue
            bind=Matrix(*args)
            a.calendar(j,"held_hpn",lower,kind,ref,mode,binding=bind)
            result["projection"][tag]=dict(count=bind.interval,saved=result["c"]["charged"]-bind.interval)
    return result


if __name__=="__main__":
    from codesign.event_sim import haidass_qkv_reuse as q, haidass_row_pair as r, haidass_pair_active as a
    from codesign.event_sim import haidass_gate_sweep as g
    panels=Path(__file__).resolve().parents[4]/q.ROOT
    route,data=q.prepare_data(panels)
    def read(name):return json.loads((panels/name).read_text())
    data.update(qkv_source=Path(q.__file__).read_text(),hrp_source=Path(r.__file__).read_text(),
                active_source=Path(a.__file__).read_text(),hqr_jobs=read("reuse/replay/schedules.json"),
                hrp_score=read("row-pair/score.json"),prior=read("row-pair/replay/score.json"),
                hra=read("row-pair/active/score.json"),sweep_source=Path(g.__file__).read_text(),
                bound=read("row-pair/active/replay/score.json"),
                layout=read("row-pair/active/sweep/guest/layout.json"),
                hgs=read("row-pair/active/sweep/physical/score.json"))
    result=route.remote(data,1,False,entry=Path(__file__))
    out=panels/"row-pair/active/sweep/consecutive/guest/layout.json"
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(out)
    for k in "cd":
        arm=result[k]
        print(k,arm["charged"],"omitted",arm["elapsed"]-arm["charged"])
    print(result["projection"])

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.169
