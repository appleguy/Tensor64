"""Generate the N1 full host reader from observed ordinary n1_step demand."""
import argparse
from bisect import bisect_right
from collections import Counter
from pathlib import Path
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLANNER = ROOT / "codesign/planner"
GUEST = ROOT / "benchmarks/n64/tinybrain_staged_native"
DECODER = ROOT / "sc64/n1"
sys.path[:0] = [str(GUEST), str(ROOT)]

from codesign.planner import pass_n1_host as reader, pass_n1, shape, timing
from codesign.tick_e2e.whole_policy import cuts, solve_wave
from codesign.event_sim.pi_cuts import pi_cuts
from codesign.tick_e2e import joint_guest as jg, joint_residency as jr, model_description as md
from codesign.planner.n1_host_graph import marker, observed, read_workload
from codesign.tick_e2e.joint_assembly import Assembly


def compile_c(source, image, binary, *options):
    subprocess.run([os.environ.get("CC", "cc"), "-std=gnu11", "-O2", "-ffp-contract=off",
                    "-I", image, "-I", DECODER, "-I", GUEST, *options, "-x", "c", "-",
                    "-lm", "-o", binary], input=source, text=True, check=True)


def run(binary, image, arguments):
    return subprocess.check_output([binary, image, *map(str, arguments)], text=True).splitlines()


def validate_image(image, catalog):
    receipt = json.loads((image / "manifest.json").read_text())
    for name, expected in catalog.manifest["files"].items():
        file = image / name
        digest = subprocess.check_output(["zhash", file], text=True).split()[0]
        if receipt["files"][name] != expected or (file.stat().st_size, digest) != (
                expected["bytes"], expected["sha256"]):
            raise ValueError(f"unexpected image payload {name}")
    if receipt["export_sha256"] != catalog.manifest["export_sha256"]:
        raise ValueError("unexpected export identity")
    return sum(1 << bits for bits in receipt["engram_bits"])


def demands(lines, catalog, token_count):
    expert = {}
    for layer, addresses in enumerate(shape.expert_addresses()["at"]):
        for index, address in enumerate(addresses):
            item = catalog.obj[f"{shape.LAYERS[layer]}.x{index}"]
            expert[address, item.bytes] = (layer, index)
    weights = sorted((offset, offset + size, name) for name, (offset, size) in catalog.cart.items())
    starts = [begin for begin, _, _ in weights]
    routes = [[[] for _ in range(shape.SITES)] for _ in range(token_count)]
    reads, rows = [], []
    for line in lines:
        kind, *fields = line.split(",")
        if kind == "R":
            rows.append(tuple(map(int, fields)))
        if kind != "C":
            continue
        pos, site, source, size = map(int, fields)
        hit = expert.get((source, size))
        if hit is None:
            i = bisect_right(starts, source) - 1
            if i < 0 or source+size > weights[i][1]:
                raise ValueError(f"unbound cartridge read {line}")
            name = weights[i][2]
        else:
            layer, index = hit
            if not 0 <= site < shape.SITES or layer != site % len(shape.LAYERS):
                raise ValueError(f"expert outside its visit {line}")
            routes[pos][site].append(index)
            name = None
        reads.append((pos, site, source, size, name))
    return reads, rows, routes


def plan_read(model, key, op, source, size, landing, solve, *, score_count=0):
    known, use = "known", "use"
    identity = f"n1.{key}"
    call = read_workload(identity, op, score_count=score_count)
    packets, carry, services = [], [], {}
    for i, (start, length) in enumerate(pi_cuts(source, size, 131072)):
        fragment = f"cut{i}"
        span = jr.CatalogSpan(fragment, model["image"], op, length, start)
        packets.append(md.Packet(fragment, span, start-source, (use,), known))
        carry.append(jr.Resident("cart", span, start, f"ready.{fragment}", identity))
        services[fragment] = (None, marker(1), marker(1))
    md.layout(model, packets, size)
    workload, requests = md.bind(model, identity, call.graph, packets, prices=call.event_prices,
                                 services=services, bindings=call.bindings)
    windows = tuple((r.address, r.address+r.band.pi_bytes) for r in carry)
    grants = {"cart": jr.Grant(windows, align=2, guard_before=0, guard_after=0),
              "rdram": jr.Grant((landing,), align=2, guard_before=0, guard_after=0)}
    policy = jr.Policy(mode="fixed", keep=tuple(("cart", r.band.id) for r in carry))
    wave = jg.Wave(workload, requests, grants, tuple(carry), policy, frozenset(), {},
                   entry=md.GRAPH_ENTRY, boundary=md.GRAPH_BOUNDARY, known=(known,), assembly=Assembly((tuple(p.key for p in packets),)))
    plan, actions = solve(wave)
    placed = {r.id: r for r in plan.reservations}
    transfers = [(t.band.source, placed[t.ram].address, t.band.pi_bytes) for t in plan.transfers]
    base = transfers[0][1]
    if any(addr-base != start-source for start, addr, _ in transfers):
        raise ValueError("noncontiguous generated object")
    return actions, transfers


def plan_row(model, index, row, row_file_bytes, row_count, cart, landing, solve):
    position, row_id, source, valid = row
    sector_bytes = 512
    rows_per_sector = sector_bytes // valid if 0 < valid <= sector_bytes else 0
    if not rows_per_sector or not 0 <= row_id < row_count:
        raise ValueError("invalid Engram row")
    lba, cell = divmod(row_id, rows_per_sector)
    offset = cell * valid
    pi_bytes = (valid + 7) // 8 * 8
    file_offset = lba * sector_bytes
    if (source != file_offset + offset or file_offset + sector_bytes > row_file_bytes
            or offset % 2):
        raise ValueError("indexed Engram row does not match the image extent")
    if tuple(cuts(source, pi_bytes, sector_bytes, sector_bytes)) != ((0, lba, offset, pi_bytes, 1),):
        raise ValueError("indexed Engram row does not fit in one SD sector")

    # The host image is the SD backing, so its LBAs are file-relative.
    identity = f"n1.indexed_row.{index}"
    band = jr.Band("row", model["image"], 0, None, "indexed_row", row_id,
                   file_offset, lba, 1, pi_bytes, valid, pi_offset=offset)
    call = read_workload(identity, "indexed_row", extent={
        "position": position, "row": row_id, "source": source, "bytes": valid})
    packet = md.Packet("row", band, 0, ("use",), "known")
    md.layout(model, (packet,), sector_bytes)
    workload, requests = md.bind(
        model, identity, call.graph, (packet,), prices=call.event_prices,
        services={"row": (marker(1), marker(1), marker(1))}, bindings=call.bindings)
    grants = {"cart": jr.Grant((cart,), align=sector_bytes, guard_before=0, guard_after=0),
              "rdram": jr.Grant((landing,), align=8, guard_before=0, guard_after=0)}
    wave = jg.Wave(workload, requests, grants, (), jr.Policy(mode="fixed"), frozenset(),
                   {"row": marker(1)},
                   entry=md.GRAPH_ENTRY, boundary=md.GRAPH_BOUNDARY, known=("known",))
    plan, actions = solve(wave)
    transfer, = plan.transfers
    placed = {r.id: r for r in plan.reservations}
    stage, dst = placed[transfer.cart], placed[transfer.ram]
    assert transfer.mode == "fill" and transfer.band == band
    assert (stage.size, dst.size) == (band.sd_bytes, band.pi_bytes)
    fields = (position, row_id, lba, band.sd_sectors, stage.address, offset, dst.address,
              band.pi_bytes, band.valid_bytes)
    events = {
        "SD_ISSUE": f"SD,{index},{lba},{file_offset},{band.sd_sectors},{stage.address}",
        "PI_ISSUE": f"ROW_PI,{index},{stage.address + offset},{dst.address},{band.pi_bytes}",
        "USE": f"ROW_USE,{index},{source},{band.valid_bytes}",
        "RELEASE": f"ROW_RELEASE,{index},{dst.address},{band.pi_bytes}",
    }
    return fields, actions, [events[op] for _, op, _, _ in actions if op in events]


def generated(catalog, tokens, reads, rows, routes, slots, gap, solve, *, row_count):
    cart_bytes = catalog.manifest["files"]["cart.bin"]["bytes"]
    plans = [pass_n1.compile_token(catalog, token_routes, slots) for token_routes in routes]
    expected = {}
    tables = []
    high = slots * timing.SLOT
    start = (high + 15) // 16 * 16 + gap
    landing = (start, start + max(size for _, _, _, size, name in reads if name))
    # Only the largest expert visit defines the common cursor array capacity.
    order = sorted(range(len(tokens)), key=lambda i: max(
        sum(len(o["fragments"]) for o in v["objects"]) for v in plans[i]["visits"]), reverse=True)
    for index, pos in enumerate(order):
        demand = reader.demand(catalog, {"visits": routes[pos]}, slots)
        plan = plans[pos]
        reader.negative(plan, demand, cart_bytes)
        c, wanted, _ = reader.lower(plan, demand, cart_bytes, suffix=f"_t{pos}_",
                                    declarations=index == 0, storage_bytes=landing[1])
        tables.append(c)
        for line in wanted[:-1]:
            op, visit, *rest = line.split(",")
            visit = pos*shape.SITES+int(visit)
            expected.setdefault(visit, []).append(",".join((op, str(visit), *rest)))
    visit_count = len(tokens)*shape.SITES
    read_rows = []
    for index, (position, site, source, size, name) in enumerate(reads):
        binding = "NULL"
        if name is not None:
            visit = visit_count+index
            actions, transfers = plan_read(plans[position]["model"], index, name, source,
                                           size, landing, solve)
            base = transfers[0][1]
            frag = ",".join(f"{{0,{src},{dst-base},{n}}}" for src, dst, n in transfers)
            tables.extend((
                f'static const struct object d_o{index}[] = {{{{{json.dumps(name)},{base},{size},MR_COUNT,0,false}}}};',
                f"static const struct fragment d_f{index}[] = {{{frag}}};",
                jg.array(f"d_a{index}", actions),
                f"static const struct visit dense{index} = {{0,1,{len(transfers)},0,d_o{index},d_f{index},"
                f"d_a{index},sizeof(d_a{index})/sizeof(*d_a{index}),NULL}};",
            ))
            binding = f"&dense{index}"
            for req, op, _, _ in actions:
                src, dst, length = transfers[req]
                if op == "PI_ISSUE":
                    expected.setdefault(visit, []).append(f"PI,{visit},{req},{src},{dst},{length}")
                elif op == "USE":
                    expected.setdefault(visit, []).append(f"USE,{visit},{req},0,{name},{src},{length},0")
        read_rows.append(f"{{{position},{site},{source},{size},{binding}}}")
    row_file_bytes = catalog.manifest["files"]["engram_rows.bin"]["bytes"]
    row_cart_base = (cart_bytes + 511) // 512 * 512
    row_cart = row_cart_base, row_cart_base + 512
    row_calls, row_expected = [], []
    for index, row in enumerate(rows):
        fields, actions, events = plan_row(plans[row[0]]["model"], index, row, row_file_bytes,
                                           row_count, row_cart, landing, solve)
        name = f"row_a{index}"
        tables.append(jg.array(name, actions))
        values = ",".join(map(str, fields))
        row_calls.append(f"{{{values},{name},sizeof({name})/sizeof(*{name})}}")
        row_expected.extend(events)
    tables.extend((
        f"enum {{ROW_FILE_BYTES={row_file_bytes}, ROW_CART_BASE={row_cart_base}}};",
        "struct row_call { unsigned position,row,lba,sectors,stage,pi_offset,ram,pi_bytes,valid; "
        "const struct jg_action *actions; size_t count; };",
        f"enum {{TOKEN_COUNT={len(tokens)}, EXPERT_VISITS={visit_count}, "
        f"EXPERT_BYTES={shape.expert_addresses()['bytes']}, ROW_COUNT={len(rows)}}};",
        "static const unsigned tokens[]={" + ",".join(map(str, tokens)) + "};",
        "static const struct visit *const token_visits[]={" +
        ",".join(f"visits_t{pos}_" for pos in range(len(tokens))) + "};",
        "struct read_call { unsigned position; int site; unsigned source,bytes; "
        "const struct visit *dense; };",
        "static const struct read_call reads[]={" + ",\n".join(read_rows) + "};",
        "static const struct row_call row_calls[]={" + (",\n".join(row_calls) or "{0}") + "};",
    ))
    return "\n".join(tables), expected, visit_count, row_expected


def check_legacy(work, image, catalog, slots):
    """Keep the original one-token all-visit runner and its sticky faults covered."""
    fixture = shape.routes()[0][0]
    plan = pass_n1.compile_token(catalog, fixture["visits"], slots)
    wanted_demand = reader.demand(catalog, fixture, slots)
    tables, wanted, _ = reader.lower(plan, wanted_demand,
                                     catalog.manifest["files"]["cart.bin"]["bytes"])
    legacy = work / f"legacy-{slots}"
    compile_c((PLANNER / "pass_n1_host.c").read_text().replace("/* PASS_TABLES */", tables), image, legacy)
    cart = image / "cart.bin"
    assert subprocess.check_output([legacy, cart, "0"], text=True).splitlines() == wanted
    faults = [subprocess.check_output([legacy, cart, str(i)], text=True).splitlines()[-1]
              for i in (1, 2)]
    assert all(line.startswith(f"RETAIN,1,{i},") for i, line in enumerate(faults, 1))
    print("legacy", slots, *faults, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image", type=Path)
    cli.add_argument("tokens", type=int, nargs="*", default=[1, 42, 110, 180])
    args = cli.parse_args()
    if not __debug__:
        cli.error("host verification needs assertions")
    if any(not 0 <= t < 2048 for t in args.tokens):
        cli.error("token outside the N1 vocabulary")
    catalog = shape.Shape()
    row_count = validate_image(args.image, catalog)
    local_host = (HERE / "n1_full_host.c").read_text()
    with TemporaryDirectory(dir=HERE, prefix="test-n1-") as folder:
        work = Path(folder)
        oracle = work / "capture"
        native = work / "native"
        compile_c(local_host, args.image, oracle)
        compile_c((DECODER / "host_token.c").read_text(), args.image, native)
        baseline = run(oracle, args.image, args.tokens)
        direct = run(native, args.image, [0, *args.tokens])
        decisions = [line for line in baseline if line.startswith("T,")]
        assert decisions == [line.replace(" ", ",") for line in direct if line.startswith("T ")]
        reads, rows, routes = demands(baseline, catalog, len(args.tokens))
        print("native", *decisions, "SD rows", len(rows), flush=True)
        bound = observed(catalog.manifest["export_sha256"], baseline, reads, routes, len(shape.LAYERS))
        graph_witness = bound.replay()
        assert sum("dispatch" in b for b in bound.bindings.values()) == len(args.tokens)*shape.SITES
        assert len(bound.bindings[md.GRAPH_BOUNDARY]["outputs"]) == len(args.tokens)
        print("graph", len(bound.graph.events), "events", len(bound.graph.leases), "KV leases",
              graph_witness["makespan_ticks"], "ordinal ticks", flush=True)
        for slots, gap in ((68, 0), (34, 4096)):
            check_legacy(work, args.image, catalog, slots)
            tables, expected, visits, row_expected = generated(
                catalog, args.tokens, reads, rows, routes, slots, gap, solve_wave, row_count=row_count)
            source = (PLANNER / "pass_n1_host.c").read_text().replace("/* PASS_TABLES */", tables)
            binary = work / f"plan-{slots}"
            compile_c(source + "\n" + local_host, args.image, binary, "-DN1_FULL_HOST")
            lines = run(binary, args.image, args.tokens)
            actual = {}
            numeric, row_actual = [], []
            for line in lines:
                kind, i, *_ = line.split(",")
                if kind in ("PI", "USE", "HANDBACK"):
                    actual.setdefault(int(i), []).append(line)
                elif kind in ("SD", "ROW_PI", "ROW_USE", "ROW_RELEASE"):
                    row_actual.append(line)
                else:
                    numeric.append(line)
            assert numeric == baseline
            assert actual == expected
            assert row_actual == row_expected
            if slots == 68:
                for event in row_actual:
                    print(event)
            loads = Counter(
                "experts" if name is None else
                "embedding" if site == 99 and name.startswith("head.") and size < 1024 else
                "head" if name.startswith("head.") else
                "engram_projection" if name.startswith("ngram") else
                name.split(".")[0] if name.startswith(("stem", "coda")) else
                "core_nonexpert"
                for _, site, _, size, name in reads)
            stats = Counter()
            for key, events in actual.items():
                prefix = "expert" if key < visits else "other"
                for event in events:
                    kind, *fields = event.split(",")
                    if kind == "PI":
                        stats[f"{prefix}_pi"] += 1
                        stats[f"{prefix}_bytes"] += int(fields[-1])
                        if prefix == "other" and "other_first_dest" not in stats:
                            stats["other_first_dest"] = int(fields[-2])
                    elif kind == "USE":
                        stats[f"{prefix}_fragment_uses"] += 1
            print(slots, "slots", json.dumps(dict(stats), sort_keys=True), flush=True)
            if slots == 68:
                print("logical cart reads", json.dumps(dict(loads), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
