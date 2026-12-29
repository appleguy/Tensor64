"""Bind Sim's staged sidecar to the existing executor ABI and BASE event IDs."""
import argparse
import json
from pathlib import Path
import sys

# Allow invocation from this handoff or beside v8_lower_plan.py on trunk.
def checkout(directory):
    # On trunk the module sits beside v8_lower_plan.py. The lane's lower.py
    # symlink targets that same checkout, independent of the caller's cwd.
    lowerer = directory / "v8_lower_plan.py"
    if not lowerer.is_file():
        lowerer = directory / "lower.py"
    return lowerer.resolve(strict=True).parents[3]


REPO = checkout(Path(__file__).resolve().parent)
sys.path[:0] = [str(REPO), str(REPO / "benchmarks/n64/tinybrain")]
from codesign.event_sim.v8_packed_staged_plan import export_staged_plan
from v8_lower_plan import lower, require


def lower_staged(base, symbol, staged, candidate=None):
    """Accept exactly the v1 edges implemented by v8p_pump and v8p_finish.

    The first use is serialized in candidate order. No transfer readiness is
    inferred from the serial release field. Separate SD and PI tickets enforce
    the admitted batch's transfer edges. Reject extra or missing edges.
    """
    _, ids = lower(base, symbol, candidate)
    pools = staged["required_slot_bytes"]
    order = candidate["issue_order"] if candidate else staged["issue_order"]
    expected = export_staged_plan(base, cart_slots=len(pools["cart"]),
                                  ram_slots=len(pools["ram"]), issue_order=order)
    require(staged == expected, "staged plan differs from Sim's supported bindings or edges")
    # Each request is unique in a band-major BASE. Keep its original numeric
    # identity even when the candidate permutes rows.
    numbers = {kind: {key: code for code, key in table.items()} for kind, table in ids.items()}
    op = numbers["op"]
    positions = base["position_ids"]
    previous = op["route_and_prepare"]
    source = ['#include "v8_executor.h"']
    batches = []
    for i, (group, batch) in enumerate(zip(base["experts"], staged["batches"], strict=True)):
        prefix = f"{symbol}_{i}"
        consumers = group["consumers"]
        source.append(f"static const struct v8x_consumer {prefix}_uses[] = {{")
        for c in consumers:
            pos = c["position_id"]
            source.append(f"{{{pos},{positions.index(pos)},{c['rank']}}},")
        source += ["};", f"static const struct v8x_op {prefix}_ops[V8X_BANDS] = {{"]
        requests = {r["op_id"]: r for r in group["requests"]}
        next_row = {"gate": 0, "up": 0}
        for row in batch["requests"]:
            key = row["op_id"]
            r = requests[key]
            stage = r["stage"]
            require(r["row_start"] == next_row[stage], "executor requires ascending stage rows")
            next_row[stage] += 64
            cart, ram = row["cart_slot"], row["ram_slot"]
            require(type(cart) is int and type(ram) is int, "noninteger staged slot")
            first = (key, consumers[0]["position_id"], consumers[0]["rank"])
            fields = (op[key], numbers["request"][key], numbers["packet"][row["packet_id"]],
                      numbers["lease"][key+".landing"], numbers["consumer"][first], previous,
                      row["image_offset"], row["pi_bytes"], row["sd_bytes"],
                      r["row_start"], int(stage == "up"), cart, ram)
            require(all(type(x) is int and 0 <= x <= 0xffffffff for x in fields), "bad field")
            source.append("{" + ",".join(map(str, fields)) + "},")
            previous = op[key]
        source.append("};")
        drain, down = op[batch["drain"]["op_id"]], op[batch["native_down"]["completion"]]
        batches.append(f"{{{prefix}_uses,{prefix}_ops,{previous},{drain},{drain},{down},"
                       f"{group['expert']},{len(consumers)}}},")
        previous = down
    source += [f"static const struct v8x_batch {symbol}_batches[] = {{", *batches, "};",
               f"static const struct v8x_plan {symbol} = {{{symbol}_batches,"
               f"{op['route_and_prepare']},{previous},{base['layer']},{len(positions)},{len(batches)}}};",
               f"enum {{ {symbol}_carts = {len(pools['cart'])}, {symbol}_rams = {len(pools['ram'])} }};"]
    return "\n".join(source)+"\n", ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("symbol")
    parser.add_argument("--staged", type=Path, required=True)
    parser.add_argument("--order", type=Path)
    args = parser.parse_args()
    code, ids = lower_staged(json.loads(args.plan.read_text()), args.symbol,
                             json.loads(args.staged.read_text()),
                             json.loads(args.order.read_text()) if args.order else None)
    Path(args.symbol+".inc").write_text(code)
    Path(args.symbol+".ops.json").write_text(json.dumps(ids.pop("op"), indent=1)+"\n")
    Path(args.symbol+".ids.json").write_text(json.dumps(ids, indent=1)+"\n")
# packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
