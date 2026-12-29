"""Build reusable host transfer templates before accepting any N1 tokens."""
import argparse
from collections import Counter
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from codesign.planner import n1_full_host as host
from codesign.tick_e2e import joint_guest as jg

HERE = Path(__file__).resolve().parent
PI_PAGE = 131072


def tables(catalog, row_count):
    """One graph compilation per transport geometry, independent of routing."""
    model, _, _, _ = host.pass_n1.inputs(catalog, host.shape.TOPK + 2)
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
    expert_base, other_base = 0, (expert_bytes+15)//16*16
    sd_base = (other_base+other_bytes+15)//16*16
    text = [
        f"enum {{LIVE_MAX_FRAGMENTS=2, LIVE_PI_PAGE={PI_PAGE}, LIVE_RAM_BYTES={sd_base+512}, "
        f"LIVE_ROW_BYTES={row_bytes}, LIVE_ROW_COUNT={row_count}, LIVE_EXPERT_BYTES={expert_bytes}, "
        f"LIVE_CART_BYTES={cart_bytes}, LIVE_ROW_FILE_BYTES={row_file_bytes}}};",
        "struct live_template { unsigned base,capacity; const struct jg_action *actions; "
        "size_t actions_count; };",
        "struct live_range { unsigned source,size; int layer,id; };",
    ]
    ranges = []
    for source, size in ordered:
        layer, expert = experts.get(source, (-1, -1))
        ranges.append(f"{{{source},{size},{layer},{expert}}}")
    text.append("static const struct live_range live_ranges[]={" + ",\n".join(ranges) + "};")
    for kind, base, capacity in (("expert", expert_base, expert_bytes),
                                 ("other", other_base, other_bytes)):
        if not 2 < capacity <= PI_PAGE:
            raise ValueError("cart template supports one or two page fragments")
        entries = []
        for count, source in enumerate((0, PI_PAGE-2), 1):
            actions, transfers = host.plan_read(model, f"live.{kind}.{count}", kind, source,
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
    text.extend((jg.array("live_sd_actions", actions),
                 f"static const struct live_template live_sd={{{fields[6]},512,live_sd_actions,"
                 "sizeof(live_sd_actions)/sizeof(*live_sd_actions)};"))
    return "\n".join(text)


def source(image):
    catalog = host.shape.Shape()
    row_count = host.validate_image(image, catalog)
    base = (host.HERE / "n1_full_host.c").read_text()
    binding = (HERE / "n1_live_host.c").read_text().replace("/* LIVE_TABLES */", tables(catalog, row_count))
    return base.replace('#include "n1_live_host.c"', binding)


def prove_live(actual, baseline, tokens):
    numeric, routes, next_rank = [], {}, {}
    binds = 0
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
        else:
            numeric.append(line)
    assert numeric == baseline
    assert sum(moves.values()) == sum(line.startswith(("C,", "R,")) for line in baseline)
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


def verify(image, work):
    live, oracle = work/"live", work/"oracle"
    program = source(image)
    host.compile_c(program, image, live, "-DN1_LIVE_ROUTES")
    first, changed = (1, 42, 110, 180), (1, 43, 111, 181)
    first_run, changed_run = host.run(live, image, first), host.run(live, image, changed)
    host.compile_c((host.HERE / "n1_full_host.c").read_text(), image, oracle)
    a = prove_live(first_run, host.run(oracle, image, first), first)
    b = prove_live(changed_run, host.run(oracle, image, changed), changed)
    assert all(a[0,s] == b[0,s] for s in range(host.shape.SITES))
    edits = [key for key in a if a[key] != b[key]]
    assert edits and min(edits)[0] == 1
    print("same executable, shared prefix unchanged,", len(edits), "changed ordered routes")

    fault = work/"fault"
    host.compile_c(program, image, fault, "-DN1_LIVE_ROUTES", "-DN1_LIVE_REJECT_ROUTE")
    bad = subprocess.run([fault, image, "1"], text=True, capture_output=True)
    assert bad.returncode < 0 and "expert demand differs from live route" in bad.stderr
    print("mutated admitted route rejected before expert PI issue")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if not __debug__:
        cli.error("host verification needs assertions")
    if args.output:
        host.compile_c(source(args.image), args.image, args.output, "-DN1_LIVE_ROUTES")
    else:
        with TemporaryDirectory(dir=HERE, prefix="verify-live-") as work:
            verify(args.image, Path(work))


if __name__ == "__main__":
    main()
