"""Build reusable host transfer templates before accepting any N1 tokens."""
import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from codesign.planner import n1_full_host as host, timing
from codesign.planner.n1_retained import PI_PAGE, retained_table
from codesign.tick_e2e import joint_guest as jg, placement, shape_placement, whole_token, window_pack
from codesign.tick_e2e.event_ir import Event, Graph

HERE = Path(__file__).resolve().parent
DEFAULT_WINDOW = (0, 3 * 1024 * 1024)
GUARD = 16


def cpu_geometry(image, work):
    header = (HERE / "n1_live_geometry.h").read_text()
    probe = """#include <stdio.h>
#define N1_TOKEN
#include "n1.h"
""" + header + """
static void n1_read(void *dst, uint32_t source, uint32_t size) { (void)dst; (void)source; (void)size; }
static void n1_row(uint8_t *dst, uint32_t row) { (void)dst; (void)row; }
#define REPORT(name, size, align) printf("%s,%zu,%zu\\n",#name,(size_t)(size),(size_t)(align));
int main(void) { N1_LIVE_CPU_REGIONS(REPORT) }
"""
    binary = work / "n1-abi"
    host.compile_c(probe, image, binary)
    lines = subprocess.check_output([binary], text=True).splitlines()
    return {name: (int(size), int(align))
            for name, size, align in (line.split(",") for line in lines)}


def place(geometry, window):
    start, end = window
    windows = [dict(id="host", start=start, end=end)]
    objects = [dict(id=name, size=size, alignment=align, guard_before=GUARD, guard_after=GUARD)
               for name, (size, align) in geometry.items()]
    addresses = window_pack.pack(objects, windows, ())
    window_pack.validate(objects, windows, (), addresses)
    check_placement(geometry, window, addresses)
    return addresses


def check_placement(geometry, window, addresses):
    # The static Tick checker sees an independent conservative lifetime for
    # each guarded allocation. Even synchronous landings cannot alias state.
    order = ("allocate", "finish")
    graph = Graph((Event("allocate", "allocate", (), (), "host"),
                   Event("finish", "handback", ("allocate",), (), "host")))
    buffers = [placement.Buffer(name, size + 2 * GUARD, 1, *order)
               for name, (size, _) in geometry.items()]
    if any(base % geometry[name][1] for name, base in addresses.items()):
        raise ValueError("misaligned N1 working region")
    placement.verify(graph, order, buffers, window[1] - window[0],
                     {name: base - GUARD - window[0] for name, base in addresses.items()})


def head_templates(catalog, model, landing, logits):
    """Solve the native host's W8 reads and publish logits after the last dot.

    n1_w8_go collects dots and scales in order. Only after it returns can
    n1_w8_get publish the FP32 vector for argmax and the host readback.
    Live cart callbacks relocate the resulting actions by fragment count.
    """
    start, end = logits
    count, remainder = divmod(end - start, 4)
    if count <= 0 or remainder or start % 4:
        raise ValueError("invalid N1 logit buffer extent")
    heads = sorted((k for k in catalog.cart if k.startswith("head.")),
                   key=lambda k: int(k.split(".")[1]))
    if not heads or heads != [f"head.{i}" for i in range(len(heads))]:
        raise ValueError("incomplete N1 head catalog")
    writer, reader = "logits.publish", "logits.readback"
    streams, profiles = [], {}

    def solve(wave):
        plan, actions = host.solve_wave(wave)
        if name == heads[-1]:
            binding = {**plan.bindings.get(writer, {}), "fixed_result": (start, end, reader),
                       "result_source": plan.transfers[-1].id}
            plan = replace(plan, bindings={**plan.bindings, writer: binding})
        streams.append((name, plan, None))
        return plan, actions

    for name in heads:
        source, size = catalog.cart[name]
        actions, transfers = host.plan_read(
            model, name, name, source, size, landing, solve,
            score_count=count if name == heads[-1] else 0)
        expected = [(at, landing[0] + at-source, length)
                    for at, length in host.pi_cuts(source, size, PI_PAGE)]
        if (transfers != expected or
                actions != profiles.setdefault(len(expected), actions)):
            raise ValueError("N1 head cannot use the live relocation template")
    whole_token.join(streams, after={heads[-1]: ((reader, None),)})
    return profiles


def tables(catalog, row_count, geometry, window, retained_slots=0):
    """Compile the fixed head sequence and reusable transport geometries before routing."""
    if type(retained_slots) is not int or not 0 <= retained_slots <= len(host.shape.LAYERS)*host.shape.TOPK:
        raise ValueError("invalid retained expert slot count")
    model, grant, values, _ = host.pass_n1.inputs(catalog, max(1,retained_slots) + 2)
    addresses = host.shape.expert_addresses()
    experts = {offset: (layer, expert)
               for layer, starts in enumerate(addresses["at"])
               for expert, offset in enumerate(starts)}
    expert_bytes = addresses["bytes"]
    ordered = sorted(catalog.cart.values())
    if any(a+n > b for (a, n), (b, _) in zip(ordered, ordered[1:])):
        raise ValueError("ambiguous cart catalog")
    if any(size != expert_bytes for source, size in ordered if source in experts):
        raise ValueError("incompatible expert extent")
    cart_bytes = catalog.manifest["files"]["cart.bin"]["bytes"]
    row_file_bytes = catalog.manifest["files"]["engram_rows.bin"]["bytes"]
    row_bytes, remainder = divmod(row_file_bytes, row_count)
    if remainder or not row_bytes or 512 % row_bytes or any(a+n > cart_bytes for a, n in ordered):
        raise ValueError("incompatible host image extent")
    other_bytes = max(n for _, n in ordered)
    geometry = dict(geometry, expert=(expert_bytes, 16), other=(other_bytes, 16), row=(512, 16))
    if retained_slots:
        geometry["retained"] = retained_slots*timing.SLOT, 16
    placed = place(geometry, window)
    slots, retained_bases = [], {}
    if retained_slots:
        layout, _ = shape_placement.compile_slots(model, grant, values)
        if len(layout["slots"]) != retained_slots:
            raise ValueError("ranked placement did not fill the requested slots")
        start = placed.pop("retained")
        del geometry["retained"]
        layers = {index: layer["layer"] for layer in layout["layers"] for index in layer["slots"]}
        for index, slot in enumerate(layout["slots"]):
            lo, hi = slot["payload"]
            if (hi-lo != expert_bytes or slot["allocation"] != [lo-GUARD,hi+GUARD]):
                raise ValueError("invalid retained slot guard or payload")
            name = f"retained_{index}"
            geometry[name] = expert_bytes, 16
            placed[name] = start+lo
            slots.append(f"{{{layers[index]},LIVE_{name}}}")
            retained_bases.setdefault(layers[index], placed[name])
        check_placement(geometry, window, placed)
    expert_base, other_base, sd_base = (placed[k] for k in ("expert", "other", "row"))
    ram_bytes = max(base + geometry[k][0] + GUARD for k, base in placed.items())
    alignment = max(align for _, align in geometry.values())
    text = [
        f"enum {{LIVE_MAX_FRAGMENTS=2, LIVE_PI_PAGE={PI_PAGE}, LIVE_RAM_BYTES={ram_bytes}, "
        f"LIVE_RAM_ALIGNMENT={alignment}, LIVE_GUARD={GUARD}, "
        f"LIVE_ROW_BYTES={row_bytes}, LIVE_ROW_COUNT={row_count}, LIVE_EXPERT_BYTES={expert_bytes}, "
        f"LIVE_CART_BYTES={cart_bytes}, LIVE_ROW_FILE_BYTES={row_file_bytes}, "
        f"LIVE_RETAINED_COUNT={retained_slots}}};",
        "struct live_template { unsigned base,capacity; const struct jg_action *actions; "
        "size_t actions_count; };",
        "struct live_retained { unsigned count; struct live_fragment fragments[LIVE_MAX_FRAGMENTS]; "
        "struct live_template fill,hit; };",
        "struct live_range { unsigned source,size; int layer,id; const struct live_retained *retained; };",
    ]
    text.append("enum {" + ",".join(f"LIVE_{k}={base},LIVE_{k}_SIZE={geometry[k][0]}"
                                      for k, base in placed.items()) + "};")
    text.append("struct live_slot { int layer; unsigned base; };")
    text.append("static const struct live_slot live_slots[]={"
                + (",".join(slots) or "{-1,0}") + "};")
    text.append("struct live_region { const char *name; unsigned base,size; };")
    records = ",".join(f'{{"{k}",LIVE_{k},LIVE_{k}_SIZE}}' for k in placed)
    text.append("static const struct live_region live_regions[]={" + records + "};")
    recipes, refs = retained_table(model["image"], ordered, experts, retained_bases)
    text.extend(recipes)
    ranges = []
    for source, size in ordered:
        layer, expert = experts.get(source, (-1, -1))
        ranges.append(f"{{{source},{size},{layer},{expert},{refs.get(source, 'NULL')}}}")
    text.append("static const struct live_range live_ranges[]={" + ",\n".join(ranges) + "};")
    for kind, base, capacity in (("expert", expert_base, expert_bytes),
                                 ("other", other_base, other_bytes)):
        if not 2 < capacity <= PI_PAGE:
            raise ValueError("cart template supports one or two page fragments")
        entries = []
        profiles = (head_templates(catalog, model, (base, base+capacity),
                                   (placed["logits"], placed["logits"]+geometry["logits"][0]))
                    if kind == "other" else {})
        for count, source in enumerate((0, PI_PAGE-2), 1):
            actions = profiles.get(count)
            if actions is None:
                actions, transfers = host.plan_read(
                    model, f"live.{kind}.{count}", kind, source,
                    capacity, (base, base+capacity), host.solve_wave)
                if len(transfers) != count or transfers[0][1] != base:
                    raise ValueError("shared planner returned a different relocation geometry")
            name = f"live_{kind}_{count}"
            text.append(jg.array(name, actions))
            entries.append(f"{{{base},{capacity},{name},sizeof({name})/sizeof(*{name})}}")
        text.append(f"static const struct live_template live_{kind}[]={{" + ",".join(entries) + "};")
    stage = (cart_bytes+511)//512*512
    fields, actions, _ = host.plan_row(model, 0, (0, 1, row_bytes, row_bytes), row_file_bytes,
                                       row_count, (stage, stage+512), (sd_base, sd_base+512),
                                       host.solve_wave)
    if fields[6] != sd_base:
        raise ValueError("indexed row did not use the checked placement")
    text.extend((jg.array("live_sd_actions", actions),
                 f"static const struct live_template live_sd={{{fields[6]},512,live_sd_actions,"
                 "sizeof(live_sd_actions)/sizeof(*live_sd_actions)};"))
    return "\n".join(text)


def prepare(image, work):
    catalog = host.shape.Shape()
    return catalog, host.validate_image(image, catalog), cpu_geometry(image, work)


def source(prepared, window=DEFAULT_WINDOW, retained_slots=0):
    catalog, row_count, geometry = prepared
    base = (host.HERE / "n1_full_host.c").read_text()
    binding = (HERE / "n1_live_host.c").read_text()
    binding = binding.replace('#include "n1_live_geometry.h"', (HERE / "n1_live_geometry.h").read_text())
    binding = binding.replace("/* LIVE_TABLES */", tables(catalog, row_count, geometry, window, retained_slots))
    return base.replace('#include "n1_live_host.c"', binding)


def prove_live(actual, baseline, tokens):
    numeric, routes, next_rank = [], {}, {}
    binds = hits = 0
    moves = Counter()
    for line in actual:
        kind, *fields = line.split(",")
        if kind == "LIVE_ROUTE":
            position, site, *ids = map(int, fields)
            key = position, site
            assert key not in routes and len(ids) == len(set(ids)) == host.shape.TOPK
            routes[key] = ids
            next_rank[key] = 0
        elif kind == "LIVE_BIND":
            position, site, rank, expert, _ = map(int, fields)
            key = position, site
            assert next_rank[key] == rank and routes[key][rank] == expert
            next_rank[key] += 1
            binds += 1
        elif kind == "LIVE_TRANSFER":
            sd, fragments = map(int, fields)
            moves[sd, fragments] += 1
        elif kind == "LIVE_RETAIN":
            _, _, _, _, _, _, hit, _ = map(int,fields)
            hits += hit
        elif kind not in ("LIVE_MEMORY", "LIVE_PI", "LIVE_WEIGHT_HIGH"):
            numeric.append(line)
    assert numeric == baseline
    assert sum(moves.values()) + hits == sum(line.startswith(("C,", "R,")) for line in baseline)
    assert moves[1, 1] == sum(line.startswith("R,") for line in baseline)
    assert moves[0, 1] and moves[0, 2]
    assert set(routes) == {(p, s) for p in range(len(tokens)) for s in range(host.shape.SITES)}
    assert set(next_rank.values()) == {host.shape.TOPK}
    assert sum(len(line.split(","))-2 for line in numeric if line.startswith("Y,")) == 2048*len(tokens)
    print("live", tokens, len(routes), "routes", binds, "expert bindings",
          *(line for line in numeric if line.startswith("T,")), flush=True)
    print("template uses", moves[0, 1], "one-fragment cart,", moves[0, 2],
          "two-fragment cart,", moves[1, 1], "indexed SD", flush=True)
    return routes


def memory_trace(lines):
    extents, transfers = {}, []
    peak = 0
    for line in lines:
        kind, *fields = line.split(",")
        if kind == "LIVE_MEMORY":
            name, start, size = fields
            assert name not in extents
            extents[name] = int(start), int(size)
        elif kind == "LIVE_PI":
            transfers.append(tuple(map(int, fields)))
        elif kind == "LIVE_WEIGHT_HIGH":
            peak, = map(int, fields)
    landings = {base: (name, size) for name, (base, size) in extents.items()
                if name in ("expert", "other", "row") or name.startswith("retained_")}
    assert transfers and 0 < peak <= extents["weights"][1]
    for sd, base, dst, size in transfers:
        name, grant = landings[base]
        assert bool(sd) == (name == "row") and base <= dst < dst+size <= base+grant
    objects = [dict(id=name, size=size, alignment=1, guard_before=GUARD, guard_after=GUARD)
               for name, (_, size) in extents.items()]
    addresses = {name: base for name, (base, _) in extents.items()}
    end = max(base + size + GUARD for base, size in extents.values())
    window_pack.validate(objects, [dict(id="host", start=0, end=end)], (), addresses)
    return extents, transfers, peak


def verify(image, work, window=DEFAULT_WINDOW, retained_slots=0):
    live, moved, oracle = work/"live", work/"moved", work/"oracle"
    prepared = prepare(image, work)
    program = source(prepared, window, retained_slots)
    host.compile_c(program, image, live, "-DN1_LIVE_ROUTES")
    first, changed = (1, 42, 110, 180), (1, 43, 111, 181)
    first_run, changed_run = host.run(live, image, first), host.run(live, image, changed)
    host.compile_c((host.HERE / "n1_full_host.c").read_text(), image, oracle)
    first_oracle, changed_oracle = host.run(oracle, image, first), host.run(oracle, image, changed)
    a = prove_live(first_run, first_oracle, first)
    b = prove_live(changed_run, changed_oracle, changed)
    shift = 65536
    translated = tuple(address+shift for address in window)
    host.compile_c(source(prepared, translated, retained_slots), image, moved, "-DN1_LIVE_ROUTES")
    for prompt, expected, original in ((first, first_oracle, first_run),
                                       (changed, changed_oracle, changed_run)):
        shifted_run = host.run(moved, image, prompt)
        assert prove_live(shifted_run, expected, prompt) == (a if prompt == first else b)
        old_regions, old_moves, peak = memory_trace(original)
        new_regions, new_moves, peak2 = memory_trace(shifted_run)
        assert new_regions == {k: (address+shift, size) for k,(address,size) in old_regions.items()}
        assert new_moves == [(sd, base+shift, dst+shift, size) for sd,base,dst,size in old_moves]
        assert peak == peak2
        print("placement", old_regions, "weight destination high water", peak, flush=True)
        old_expert = next(dst for _,base,dst,_ in old_moves if base == old_regions["expert"][0])
        new_expert = next(dst for _,base,dst,_ in new_moves if base == new_regions["expert"][0])
        print("expert PI callback", old_expert, "->", new_expert, "all PI fragments", len(new_moves), flush=True)
    required = sum(size + 2*GUARD for _,size in old_regions.values())
    try:
        source(prepared, (0, required-1), retained_slots)
    except window_pack.NoPlacement:
        print("undersized grant rejected before template generation", flush=True)
    else:
        raise AssertionError("undersized grant accepted")
    geometry = {k: (size, 1) for k,(_,size) in old_regions.items()}
    invalid = {k: base for k,(base,_) in old_regions.items()}
    invalid["expert"] = invalid["kv"]
    try:
        check_placement(geometry, window, invalid)
    except ValueError:
        print("independent Tick checker rejected expert/KV overlap", flush=True)
    else:
        raise AssertionError("expert/KV overlap accepted")
    assert all(a[0,s] == b[0,s] for s in range(host.shape.SITES))
    edits = [key for key in a if a[key] != b[key]]
    assert edits and min(edits)[0] == 1
    print("same executable, shared prefix unchanged,", len(edits), "changed ordered routes")

    fault = work/"fault"
    host.compile_c(program, image, fault, "-DN1_LIVE_ROUTES", "-DN1_LIVE_REJECT_ROUTE")
    bad = subprocess.run([fault, image, "1"], text=True, capture_output=True)
    assert bad.returncode < 0 and "expert demand differs from live route" in bad.stderr
    print("mutated admitted route rejected before expert PI issue")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--work-dir", type=Path)
    cli.add_argument("--retained-slots", type=int, default=0,
                     help="ranked expert slots in the guarded host grant")
    cli.add_argument("--ram-window", type=int, nargs=2, metavar=("START", "END"), default=DEFAULT_WINDOW)
    args = cli.parse_args(argv)
    if not __debug__:
        cli.error("host verification needs assertions")
    with TemporaryDirectory(dir=args.work_dir or HERE, prefix="verify-live-") as work:
        if args.output:
            host.compile_c(source(prepare(args.image, Path(work)), args.ram_window, args.retained_slots),
                           args.image, args.output, "-DN1_LIVE_ROUTES")
        else:
            verify(args.image, Path(work), args.ram_window, args.retained_slots)


if __name__ == "__main__":
    main()
