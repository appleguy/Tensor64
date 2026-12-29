"""Expose page-contained head/dense bindings and causal whole-expert slot leases."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

from .v8_native_buffers import projection_runs
from .v8_native_combined import Transfer, price
from .v8_native_overlap import ATTENTION, EXPERT, bands
from .v8_native_residency import EXPERT_SLOT, MIB, PAGE, Experts, key, pin_map, prompt_admissions, rounded, split_pi
from .v8_sd_answer import SECTOR, STOP, model_layout, projection, stages
from .v8_sd_profile import HZ, callbacks, guest_arm, observations

CAPACITY = 48*MIB


def native_history(tape, routes, case, *, decode_rank=4):
    if not 1 <= decode_rank <= 4:
        raise ValueError("unsupported native decode rank")
    tags = {k: list(map(int, v.split(","))) for k, c, v, *_ in
            (line.split("\t") for line in tape.splitlines())
            if c == case and k in ("PROMPT", "OUT")}
    prompt, predictions = tags["PROMPT"], tags["OUT"]
    rows = []
    for line in routes.splitlines():
        fields = line.split("\t")
        if fields[:2] != ["STEP", case] or fields[3] != "free":
            continue
        i, token, guess = map(int, fields[4:7])
        rank = decode_rank if i else 4
        if fields[2] != str(rank):
            continue
        ids = list(map(int, fields[7].split(",")))
        if i != len(rows) or len(ids) != (len(prompt) if i == 0 else 1)*12*rank:
            raise ValueError("not the exact native free history")
        groups = [ids[j:j+rank] for j in range(0, len(ids), rank)]
        if any(len(set(g)) != rank or min(g) < 0 or max(g) >= 24 for g in groups):
            raise ValueError("invalid native expert ranks")
        rows.append((token, guess, groups))
    if (not prompt or len(prompt) > 32 or len(prompt)+len(predictions) > 128
            or predictions[-1] not in STOP or any(x in STOP for x in predictions[:-1])
            or [(t, g) for t,g,_ in rows] != list(zip([prompt[-1], *predictions[:-1]], predictions))):
        raise ValueError("not a complete native c128 history")
    return prompt, predictions, [g for _,_,g in rows]


def expert_only(history):
    """Use the native projection span generator for a second tape, without vocab inputs."""
    reqs, work = [], {}
    for step, groups in enumerate(history):
        phase = f"decode{step}" if step else "prefill"
        for layer, (down, tensors) in enumerate(model_layout()[2]):
            selected = groups[layer::12]
            if layer == 11:
                selected = selected[-1:]
            visits = Counter(e for row in selected for e in row)
            for e, jobs in sorted(visits.items()):
                for item in EXPERT:
                    rows, width = (768, down) if item == "down" else (512, 432)
                    offset = tensors[item]+e*rows*width
                    for i, req in enumerate(projection(phase, item, offset, rows, width)):
                        work[len(reqs)] = SimpleNamespace(phase=phase, layer=layer, expert=e, jobs=jobs,
                                                          item=item, number=i)
                        reqs.append(req)
    return list(callbacks(reqs)), work


def pieces(r, addr):
    chunks, shift = [], 0
    for size in split_pi(addr, r.sectors*SECTOR):
        chunks.append(dict(cart_byte=addr+shift, file_sector=r.file_sector+shift//SECTOR, bytes=size))
        shift += size
    return chunks


def expert_leases(rows, work, start, count, capacity=CAPACITY):
    if not 0 <= count <= (capacity-start)//EXPERT_SLOT or start % PAGE:
        raise ValueError("expert slots overlap the fixed cart allocation")
    selected = sorted(prompt_admissions(work, count, 12))
    eligible = {(w.layer, w.expert): w.jobs for w in work.values()
                if w.phase == "prefill" and w.item == "gate" and w.number == 0}
    pool = Experts(start, count)
    seen = {}
    leases, transfers = [], {}
    phase = defaultdict(Counter)
    for r in rows:
        if r.item not in EXPERT or guest_arm(r) != "fast":
            continue
        band = work[r.file_call]
        tag = band.layer, band.expert
        if tag not in selected:
            continue
        addr, hit = pool.request(r, band)
        owner = pool.live[tag][0]
        fingerprint = tag, key(r)
        if hit != (fingerprint in seen) or addr < owner or addr+r.sectors*SECTOR > owner+EXPERT_SLOT:
            raise ValueError("invalid source lease")
        if not hit:
            if r.phase != "prefill":
                raise ValueError("prompt admission absent on first use")
            seen[fingerprint] = r.index
        cuts = pieces(r, addr)
        leases.append(dict(layer=tag[0], expert=tag[1], phase=r.phase, item=r.item, band=band.number,
                           callback=r.index, file_sector=r.file_sector, sectors=r.sectors, slot_base=owner,
                           cart_byte=addr, hit=hit, fill_callback=seen[fingerprint], pi_pieces=cuts))
        seam = len(cuts)-1
        transfers[r.index] = Transfer(hit, seam)
        phase[r.phase].update(fills=int(not hit), hits=int(hit), extra_pi_pieces=seam,
                              sd_saved_B=int(hit)*r.sectors*SECTOR)
    if pool.evictions or len(selected) != count:
        raise ValueError("changed fixed prompt selection")
    entry = dict(slots=count, selected=[dict(layer=l, expert=e, prompt_visits=eligible[l,e])
                                        for l,e in selected],
                 phases=dict(phase), total=dict(sum(phase.values(), Counter())), leases=leases)
    return entry, transfers


def assess(census, physical, tape, routes, scalar, combined, longer):
    clocks = observations(physical)
    req = list(stages(tape, routes, "b18", census["vocabulary"]))
    work = bands(req, scalar)
    rows = list(callbacks(req))
    parts, ctrl = projection_runs(census, clocks, tape, routes, scalar)
    pins = [r for r in rows if r.phase == "prefill" and guest_arm(r) == "fast"
            and r.item in ("head", *ATTENTION)]
    pins.sort(key=lambda r: r.item != "head")
    mapping, tail = pin_map(pins, 2*PAGE, CAPACITY, contained=True)
    start = rounded(tail, PAGE)
    first = {}
    fixed = {}
    for r in rows:
        addr = mapping.get(key(r)) if r.item in ("head", *ATTENTION) else None
        if addr is not None:
            already = key(r) in first
            fixed[r.index] = Transfer(already, 0)
            first.setdefault(key(r), r.index)
    if len(first) != 394 or any(len(split_pi(addr, n*SECTOR)) != 1 for (_, n),addr in mapping.items()):
        raise ValueError("changed 48 MiB geometry")
    fixed_rows = [dict(file_sector=lba, sectors=n, cart_byte=addr, fill_callback=first[lba,n])
                  for (lba,n),addr in mapping.items()]
    _, _, b18_history = native_history(tape, routes, "b18")
    rebuilt, _ = expert_only(b18_history)
    actual = [(r.phase, r.item, key(r)) for r in rows if r.item in EXPERT]
    if actual != [(r.phase, r.item, key(r)) for r in rebuilt]:
        raise ValueError("expert-only geometry disagrees with complete b18 tape")
    prompt, predictions, histories = native_history(tape, routes, longer)
    other_rows, other_work = expert_only(histories)
    b18, other = {}, {}
    for slots in range(5):
        b18[slots], expert = expert_leases(rows, work, start, slots)
        for us in (25, 100):
            out = price(parts, ctrl, fixed | expert, {}, round(us*HZ/1e6))
            b18[slots][f"chain_{us}us"] = {p: x["exposed_s"] for p,x in out.items()}
        other[slots], _ = expert_leases(other_rows, other_work, start, slots)
    origin = combined["scenarios"]["48-2-page"]["clocks"]
    for us in (25, 100):
        if any(abs(x-origin[f"chain_2_{us}us"]["phases"][p]["exposed_s"]) > 1e-10
               for p,x in b18[0][f"chain_{us}us"].items()):
            raise ValueError("drift at zero additional slots")
    return dict(evidence="SIM-UNVALIDATED", work="trial-dlq.12.55.1",
                capacity_B=CAPACITY, active_pages=[[0,PAGE],[PAGE,2*PAGE]],
                expert_region=[start,CAPACITY], expert_slot_B=EXPERT_SLOT, pinned=fixed_rows,
                b18=b18, longer=dict(case=longer, prompt=len(prompt), predictions=len(predictions),
                                     later=len(predictions)-1, scope="expert bytes and leases only", caps=other),
                packed_controls={k: {n: r["exposed_s"] for n,r in combined["scenarios"][k]["clocks"].items()}
                                 for k in ("32-2-prompt","48-2-prompt")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("census", "physical", "tape", "routes", "scalar", "combined", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--longer", default="b56")
    args = vars(parser.parse_args())
    out, longer = args.pop("out"), args.pop("longer")
    evidence = assess(**{k: p.read_text() if k in ("tape", "routes") else json.loads(p.read_text())
                         for k,p in args.items()}, longer=longer)
    evidence["inputs"] = {k: str(p) for k,p in args.items()}
    out.write_text(json.dumps(evidence, indent=2)+"\n")


if __name__ == "__main__":
    main()
