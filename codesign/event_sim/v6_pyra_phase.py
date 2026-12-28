"""Phase-aware, warm-image V8 traffic sensitivity on fixed Broad64 histories.

python -B -m codesign.event_sim.v6_pyra_phase ROOT --out SCORE

The 16K vocabulary is a storage and service substitution. It cannot decode
the recorded token IDs. No new prediction, training or grading is performed.
"""
from argparse import ArgumentParser
from base64 import b64encode
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import fmean
import subprocess
import sys

from . import v6_early_slates as early, v6_early_score as score
from . import v6_packet_turn as packet, v6_resource_run as runner
from . import v6_signed_readout as signed, v6_tied as tied
from .v6_resource_score import bind, read, MS

POLICY = "ringvalue611+row32.lookup__phase"
READERS = ("body", "a12")
SMALL = 16384
END = 0x01900000
EVIDENCE = "attention/append/readout-idle/integrated"
RETAIN = "prefill/retain/packet"


def geometry(arena, archived):
    """Allocate whole job pages for .53's frozen keys in their original order."""
    fixed, _, _ = early.allocation(arena)
    base = arena["table"][0]
    bands = tied.layout(base, SMALL)
    end = bands[-1][0] + bands[-1][1] * tied.WIDTH
    start = cursor = (end + tied.PAGE - 1) // tied.PAGE * tied.PAGE
    homes = []
    for i, (layer, key) in enumerate(list(fixed)[:38]):
        jobs = 3 if i < 37 else 2
        sectors = (1518 if early.DOWNS[layer] == 420 else 1332) - 256 * (6-jobs)
        depth = max(n for n, k in enumerate(early.WARM) if k <= sectors)
        homes.append(dict(layer=layer, key=key, start=cursor, jobs=jobs,
                          sectors=sectors, depth=depth))
        cursor += jobs * tied.PAGE
    if (cursor != END or arena["gap"][1] != END or homes != archived["natural113"]
            or archived["natural38"] != arena["gap_slots"]
            or arena["gap"][0] - start != 75 * tied.PAGE):
        raise ValueError("retention no longer matches the protected .53 footprint")
    return dict(arena, gap_slots=homes, table=[base, end], gap=[start, END], retained_pages=113)


def id_counts(prompts, sequences):
    """Show every exclusion, counting a sampled ID only once per use."""
    counts = Counter()
    for name, seq in sequences.items():
        ids = prompts[name]
        if seq[0].n_input != len(ids) or ids[-1] != seq[0].input_id or len(ids)+len(seq)>128:
            raise ValueError("prompt and decode histories diverge")
        fields = dict(prompt=ids, decode=[p.input_id for p in seq[1:]],
                      predicted=[p.next_id for p in seq])
        excluded = False
        for key, values in fields.items():
            misses = sum(v >= SMALL for v in values)
            if any(v < 0 or v >= tied.VOCAB for v in values):
                raise ValueError("unknown original vocabulary")
            counts[key] += len(values)
            counts[key+"_outside"] += misses
            counts[key+"_turns_outside"] += bool(misses)
            excluded |= bool(misses)
        counts["turns_outside"] += excluded
    # Every legal row has the same three single-piece slab reads in the
    # timing model. Check both ends of the short last band as well.
    for rows in (tied.VOCAB, SMALL):
        for token in (0, (rows-1)//tied.ROWS*tied.ROWS, rows-1):
            pieces = tied.gather(1 << 20, token, rows)
            if [n for _, n in pieces] != [1680]*3 or any(
                    a//tied.PAGE != (a+n-1)//tied.PAGE for a,n in pieces):
                raise ValueError("embedding service shape changed")
    return dict(counts)


def admit(data, seed):
    """Reprice both natural placements on the same full, last-query prompt."""
    opt, layout = data["decode"], data.pop("layout")
    prompts = seed.pf.traffic.read_prompts(data.pop("tape"))
    groups = seed.pf.traffic.read_step_zero(data.pop("trace"), prompts)
    seq = early.v6_trace.read_trace(data["routes"])[0][4, "free"]
    fixed, lazy, _ = early.allocation(data["retained"]["arena"])
    if len(seq) != 64 or seq.keys() != prompts.keys():
        raise ValueError("need all 64 prompt groups")
    arena = geometry(data["retained"]["arena"], data.pop("archived"))
    _, _, promoted = early.allocation(arena)
    more = {k:seed.Home(h["start"], h["sectors"], h["jobs"], h["depth"])
            for k,h in promoted.items()}
    _, _, original = early.allocation(data["retained"]["arena"])
    old = {k:seed.Home(h["start"], h["sectors"], h["jobs"], h["depth"])
           for k,h in original.items()}
    names = ["b01"] if data["smoke"] else list(seq)
    schedules = {k:seed.demand(prompts[k],groups[k],layout) for k in names}
    reference = data.pop("admission38")
    priced = {}
    for donor in early.DONORS:
        model = seed.pf._Model(opt["discovery"], donor, opt["costs"], True, False,
                               opt["paired"], "gate16", stream_panel=opt["stream_panel"],
                               bank="d", last_only=True, advance=True,
                               signed_panel=opt["signed_panel"], signed_bank="d")
        incoming = data["retained"]["results"][early.ARM.format(donor)]["turns"]
        priced[donor] = {}
        for name in names:
            args = (model, prompts[name], schedules[name], layout, fixed, lazy)
            _, before, ctrl = seed.prefill(*args, old, "gap_prefix")
            _, after, alt = seed.prefill(*args, more, "gap_prefix")
            base = reference[donor][name]
            if (any(base[k] != v for k,v in ctrl.items())
                    or sorted([i,k,h.depth] for (i,k),h in before.items())
                    != sorted(incoming[name]["seeded"])):
                raise ValueError(("changed .165 prefill", name, donor, ctrl, base))
            if any(ctrl[k]!=alt[k] for k in ("prefill_jobs","prefill_bytes","lazy_seeds","check")):
                raise ValueError("natural redirect changed traffic or phase")
            # Same unseeded staged expert wall for both maps. Only the
            # incremental natural admission interval changes.
            priced[donor][name] = dict(alt, unseeded_expert=base["unseeded_expert"],
                retained_expert=base["unseeded_expert"]+alt["prefill"],
                prefill_pi_bytes=base["prefill_pi_bytes"],
                unseeded_weight_bytes_saved=base["unseeded_weight_bytes_saved"])
            incoming[name] = dict(seeded=[[i,k,h.depth] for (i,k),h in after.items()],
                                  prefill=dict(alt))
    data["retained"]["arena"] = arena
    return dict(admission=priced, ids=id_counts(prompts, seq), homes=arena["gap_slots"])


def execute(job, inputs, stream):
    """Entry point inside the shared in-memory X570 bootstrap."""
    import seed
    result = admit(inputs, seed)
    result["replay"] = early.execute(inputs, stream)
    return result


def replay(root, reader, admission, smoke=False):
    """Use the original planner and its physical donors, plus the retention clock."""
    data, baseline = early.inputs(root, reader, 53715, [POLICY], 2, smoke,
                                 panel4=True, folded=True,
                                 decode_value="c" if reader=="body" else None)
    opt = data["decode"]
    opt["projection_clock"] = early.projection.position.install(opt["projection_clock"], root, "t")
    pf = runner.inputs(root, "prefill", routes=Path(data["path"]))
    old = read(root/RETAIN/"pyra/score.json")["arena"]
    data.update(tape=pf["tape"], trace=pf["trace"], layout=pf["layout"],
                archived=old, admission38=admission)
    # Reuse the shared boot and its import hook. Extend its module set with
    # the archived seed clock, and call this entry point without disk staging.
    modules = {}
    for name, mod in list(sys.modules.items()):
        if name=="codesign" or name.startswith("codesign."):
            file = getattr(mod, "__file__", None)
            modules[name] = (hasattr(mod,"__path__"), Path(file).read_text() if file else None, file)
    for name, path in (("seed", root/"prefill/retain/seed.py"),
                       ("codesign.event_sim.v6_pyra_phase", Path(__file__))):
        modules[name] = (False, path.read_text(), str(path))
    cal = Path(sys.modules["codesign.tick_e2e.sp_dma_count_spin"].__file__).with_name(
        "sp_dma_count_spin_calibration.json")
    payload = gzip.compress(json.dumps(dict(modules=modules, job="natural113", inputs=data,
                                             calibration={str(cal):cal.read_text()})).encode(),2)
    boot = runner.BOOT.replace("from codesign.event_sim.v6_resource_run import execute",
                               "from codesign.event_sim.v6_pyra_phase import execute")
    if boot == runner.BOOT:
        raise ValueError("shared loader entry point changed")
    entry = f'python3 -B -c "import base64;exec(base64.b64decode(\'{b64encode(boot.encode()).decode()}\'))"'
    raw = subprocess.run(["fleet-ssh","x570",entry],check=True,
        input=len(payload).to_bytes(8,"little")+payload+baseline.read_bytes(),stdout=subprocess.PIPE)
    return json.loads(gzip.decompress(raw.stdout))


def price_turns(pf, arm, donor, admission, legacy, head):
    """Rebind the actual prompt, one natural admission and one terminal per prediction."""
    data = arm["decoded"]
    fills = data["first_fills"]
    if data["hint_policy"] != POLICY or any(f["count"] or f["jobs"] for f in fills.values()):
        raise ValueError("only phase-matched controls without readout fills")
    prompts = pf["turns"]["full"][donor]
    rows = bind(pf, data, early.KEY.format(donor), batch="full")
    packet.charge(rows, prompts, admission)
    score.charge_fills(rows, prompts, fills)
    return [signed.replace_turn(row, legacy, head) for row in rows]


def traffic(pf, donor, entry, admission, head):
    """Complete turn traffic, including prediction zero and unchanged embedding pieces."""
    arm, _, _ = score.facts(entry, donor)
    n = len(arm["rows"])
    total = entry["total"]
    stats = head["stats"]
    pre = Counter()
    for name, costs in pf["turns"]["full"][donor].items():
        c = costs["staged"]["counters"]
        pre.update(sd_bytes=c["sd_bytes"], sd_jobs=c["sd_jobs"],
                   pi_bytes=c["pi_bytes"] + stats["pi_bytes"] - c["head_pi_bytes"],
                   pi_reads=c["pi_reads"] + admission[name]["prefill_pi_delta"]
                            + stats["requests"] - pf["head"]["stats"]["requests"])
    means = arm["means"]
    post = dict(early_sd_bytes=total["early_all"]*512, demand_sd_bytes=total["demand"]*512,
                sd_bytes=(total["early_all"]+total["demand"])*512,
                sd_jobs=total["early_jobs"]+total["cold_jobs"],
                pi_bytes=round(n*(means["body_bytes"]+means["pi_bytes"]+5040+stats["pi_bytes"])),
                pi_reads=total["pieces"]+round(n*(means["body_requests"]+3+stats["requests"])),
                expert_pi_pieces=total["pieces"])
    return dict(prefill=dict(pre), decode=post, total={k:v+post[k] for k,v in pre.items()})


def summary(rows):
    n, steps = len(rows), sum(t["steps"] for t in rows)
    return dict(turns=n, prompt=sum(t["prompt"] for t in rows), steps=steps,
                generated=steps+n, mean_s=fmean(t["turn_ms"] for t in rows)/1000,
                first_s=fmean(t["prefill_ms"] for t in rows)/1000,
                step_ms=sum(t["decode_ms"] for t in rows)/steps,
                total_s=sum(t["turn_ms"] for t in rows)/1000)


def difference(after, before):
    return {k:after[k]-before[k] for k in after}


def switching(baseline, short, rows, head):
    """Length sensitivities at fixed mean prices, never a forecast of retokenization."""
    if any(baseline[k]!=short[k] for k in ("turns","prompt","steps","generated")):
        raise ValueError("lengths changed before crossover estimate")
    saved_ms = (baseline["total_s"]-short["total_s"])*1000
    fixed_ms = (head["count"]+head["stats"]["resident_claim"]+head["stats"]["setup"])/MS
    input_ms = (short["first_s"]*1000-fixed_ms)*short["turns"]/short["prompt"]
    output_ms = short["step_ms"]
    denominator = input_ms*short["prompt"]+output_ms*short["generated"]
    return dict(mean_saved_ms=saved_ms/short["turns"], input_proxy_ms=input_ms, output_proxy_ms=output_ms,
                extra_outputs_per_turn=saved_ms/output_ms/short["turns"],
                output_only_pct=100*saved_ms/output_ms/short["generated"],
                extra_inputs_per_turn=saved_ms/input_ms/short["turns"],
                input_only_pct=100*saved_ms/input_ms/short["prompt"],
                proportional_pct=100*saved_ms/denominator,
                over_128_at_proportional=sum((t["prompt"]+t["generated"])*(1+saved_ms/denominator)>128
                                             for t in rows),
                no_spare=sum(t["prompt"]+t["generated"]==128 for t in rows))


def summarize(root, reader, outcome, admission):
    folder = root/EVIDENCE
    bound = read(folder/"signed/score.json")
    old = read(folder/(reader+".json.gz"))["policies"][POLICY]
    current = outcome["replay"]["policies"][POLICY]
    tag = packet.ARMS[reader][0]
    pf = read(folder.parent.parent/"calendar/t"/f"prefill-{tag}.json.gz")
    legacy = bound["heads"]["32000"]["legacy"]
    large, small = (bound["heads"][str(k)]["strips"] for k in (tied.VOCAB, SMALL))
    heads = {"v32_38":large, "v16_38":small, "v16_113":small}
    result = dict(ids=outcome["ids"], donors={})
    for donor in early.DONORS:
        base, alt = old[donor], current[donor]
        a, b = admission[donor], outcome["admission"][donor]
        ref = bound["results"][reader]["donors"][donor]["arms"][POLICY]
        arms = {}
        for key, head in heads.items():
            dec, fee = (alt,b) if key=="v16_113" else (base,a)
            rows = price_turns(pf,dec,donor,fee,legacy,head)
            for old_t, t in zip(ref["turns"],rows,strict=True):
                if any(t[f]!=old_t[f] for f in ("id","prompt","generated","steps","reason")):
                    raise ValueError("changed history")
                if key=="v32_38" and any(abs(old_t[f]-t[f])>1e-6 for f in
                                          ("prefill_ms","decode_ms","turn_ms")):
                    raise ValueError("failed to recover .165 timing")
            arms[key] = dict(summary=summary(rows), traffic=traffic(pf,donor,dec,fee,head), turns=rows)
        prior, reduced, more = (arms[k] for k in heads)
        contrasts = {}
        for name, left, right in (("head",prior,reduced), ("capacity",reduced,more), ("joint",prior,more)):
            deltas = [r["turn_ms"]-l["turn_ms"] for r,l in zip(right["turns"],left["turns"],strict=True)]
            contrasts[name] = dict(after_minus_before=difference(right["summary"],left["summary"]),
                faster=sum(v<0 for v in deltas), min_ms=min(deltas), max_ms=max(deltas),
                traffic={k:difference(right["traffic"][k],left["traffic"][k]) for k in left["traffic"]})
        for name,x in (("head",reduced),("joint",more)):
            contrasts[name]["switch"] = switching(prior["summary"],x["summary"],x["turns"],small)
        new, _, _ = score.facts(alt,donor)
        control, _, _ = score.facts(base,donor)
        if (new["means"]["pi_bytes"]!=control["means"]["pi_bytes"]
                or any(x[:3]!=y[:3] for x,y in zip(new["rows"],control["rows"],strict=True))):
            raise ValueError("changed expert payload or step order")
        windows = dict(components_ms=difference(new["wall_ms"],control["wall_ms"]),
                       slower_steps=sum(x[3]>y[3] for x,y in zip(new["rows"],control["rows"],strict=True)),
                       jobs={k:dict(deep=b[k]["gap_seeds"], extra_redirects=b[k]["redirected_jobs"]-a[k]["redirected_jobs"],
                                    delta_count=b[k]["prefill"]-a[k]["prefill"],
                                    extra_pi=b[k]["prefill_pi_delta"]-a[k]["prefill_pi_delta"],
                                    cursor=b[k]["prefill_jobs"]) for k in a})
        result["donors"][donor] = dict(arms=arms, contrasts=contrasts, retention=windows)
        print(reader,donor,more["summary"],contrasts["capacity"]["after_minus_before"],flush=True)
    return result


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    root = a.root.resolve()
    if not a.smoke and not a.out:
        ap.error("set --out")
    result = dict(readers={},metrics={},policy=POLICY,evidence="MODELED: fixed V8 histories",
                  reference=str(root/EVIDENCE), rows=[32000,16384],context=128)
    for reader in READERS:
        folder = root/RETAIN/"dual"
        if reader=="a12":
            folder = folder/"a12"
        old = read(folder/"price.json")["results"][reader]
        admission = {d:old[d]["full"]["dual"]["turns"] for d in early.DONORS}
        outcome = replay(root, reader, admission, a.smoke)
        if a.smoke:
            print(reader, outcome["ids"], outcome["admission"]["resident1"]["b01"], flush=True)
            continue
        result["readers"][reader] = summarize(root, reader, outcome, admission)
        for donor, data in result["readers"][reader]["donors"].items():
            prefix = f"{reader}_{donor}_"
            for key, item in data["arms"].items():
                result["metrics"].update({prefix+key+"_"+k:v for k,v in item["summary"].items()})
            result["metrics"].update({prefix+k:v for k,v in data["contrasts"]["joint"]["switch"].items()})
            for key, item in data["contrasts"].items():
                result["metrics"].update({prefix+key+"_delta_"+k:v for k,v in
                                            item["after_minus_before"].items()})
        if reader=="body":
            result["homes"] = outcome["homes"]
        elif outcome["homes"] != result["homes"]:
            raise ValueError("different reader geometries")
    if not a.smoke:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result,allow_nan=False,indent=1)+"\n")


if __name__ == "__main__":
    main()


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.170
