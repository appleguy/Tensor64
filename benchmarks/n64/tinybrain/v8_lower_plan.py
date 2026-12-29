"""Lower Sim gate exports and solver deltas to static C11. No scheduling here."""
import argparse
import json
from pathlib import Path
import re


def require(ok, message):
    if not ok:
        raise ValueError(message)


def lower(plan, symbol, candidate=None):
    require(re.fullmatch("[a-zA-Z_][a-zA-Z_0-9]*", symbol), "invalid C name")
    require(plan["schema"] == "tick-packed-reader-plan-v1", "unsupported plan")
    positions = plan["position_ids"]
    layer = plan["layer"]
    routes = plan["position_routes"]
    require(positions == [p["id"] for p in routes] == sorted(set(positions)) and
            0 < len(positions) <= 32 and all(len(p["experts"]) == 4 for p in routes),
            "position keys")
    require(plan["capacity"] == dict(gate_landing_slots=1, required_payload_bytes=28672,
                                    cart_grant=None), "unsupported grant")
    # IDs always follow the unmodified graph, even under a different permutation.
    ids = {k: {} for k in ("op", "packet", "request", "lease", "consumer")}

    def intern(kind, key):
        table = ids[kind]
        return table.setdefault(key, len(table)+1)

    def new(kind, key):
        require(key not in ids[kind], f"duplicate {key}")
        return intern(kind, key)

    op = ids["op"]
    new("op", "route_and_prepare")
    requests = {}
    groups = []
    prev = "route_and_prepare"
    for e in plan["experts"]:
        expert = e["expert"]
        active = [dict(position_id=p["id"], rank=i) for p in routes
                  for i, x in enumerate(p["experts"]) if x == expert]
        require(active == e["consumers"] and active, "expert fanout")
        batches = [active] if plan["order"] == "linked_band_major" else [[c] for c in active]
        require(plan["order"] in ("linked_band_major", "position_major_control") and
                len(e["requests"]) == 16 * len(batches) and
                len(e["gate_drains"]) == len(batches), "batch count")
        for i, consumers in enumerate(batches):
            rows = e["requests"][16*i:16*(i+1)]
            for r in rows:
                key, packet = r["op_id"], r["packet_id"]
                stage, row = r["stage"], r["row_start"]
                require(r["layer"] == layer and r["expert"] == expert and
                        stage in ("gate", "up") and row in range(0, 512, 64) and
                        packet == f"blk.{layer}.ffn_{stage}_exps.weight:{expert}:{row}" and
                        key == f"l{layer}.e{expert}.{stage}.{row}.p{consumers[0]['position_id']}",
                        "request key")
                require(r["consumers"] == consumers and
                        r["position_ids"] == [c["position_id"] for c in consumers], "fanout")
                require(r["route_predecessor"] == "route_and_prepare" and
                        r["synchronous_predecessor"] == prev and
                        r["lease_slot"] == "gate_landing_0", "base predecessor or slot")
                requests[key] = r
                new("op", key)
                new("request", key)
                new("lease", key + ".landing")
                intern("packet", packet)
                for c in consumers:
                    new("consumer", (key, c["position_id"], c["rank"]))
                prev = key + ".release"
            drain = e["gate_drains"][i]
            require(drain["predecessor"] == prev, "base drain")
            prev = drain["op_id"]
            new("op", prev)
            groups.append((expert, consumers, rows, prev,
                           e["completion"] if i+1 == len(batches) else None))
        require(e["down_predecessor"] == prev, "base down")
        prev = e["completion"]
        new("op", prev)
    require(plan["combine_predecessor"] == prev, "base combine")
    new("op", "combine")
    order = list(requests)
    scratch = None
    if candidate is not None:
        require(candidate["schema"] == "tick-packed-reader-order-v1" and
                candidate["layer"] == layer and plan["order"] == "linked_band_major",
                "candidate base")
        order = candidate["issue_order"]
        require(set(order) == set(requests) == set(candidate["requests"]) and
                len(order) == len(requests) and len(candidate["expert_boundaries"]) == len(groups),
                "permutation")
        res = candidate["resources"]
        scratch = res.get("gate_value_model")
        if scratch is not None:
            require(scratch["bytes"] == 1056 and scratch["width"] == 2 and
                    sorted(scratch["addresses"]) == [0, 528], "unsupported gate scratch")
        require(res["gate_landing_slots"] == 1 and res["rdram_bytes"] == 28672 and
                res["cart_grant"] is None and res["reads"] == len(order) and
                res["project_calls"] == len(ids["consumer"]), "candidate capacity")

    def fields(*values):
        require(all(type(v) is int and 0 <= v <= 0xffffffff for v in values), "integer range")
        return "{" + ",".join(map(str, values)) + "}"

    source = ['#include "v8_executor.h"']
    offsets = {}
    initializers = []
    prev = "route_and_prepare"
    last_release = None
    for i, (expert, consumers, rows, drain, down) in enumerate(groups):
        batch = order[16*i:16*(i+1)]
        require(set(batch) == {r["op_id"] for r in rows}, "crossed native down")
        live_rows = {}
        prefix = f"{symbol}_{i}"
        source.append(f"static const struct v8x_consumer {prefix}_uses[] = {{")
        for c in consumers:
            pos = c["position_id"]
            source.append(fields(pos, positions.index(pos), c["rank"]) + ",")
        source += ["};", f"static const struct v8x_op {prefix}_ops[V8X_BANDS] = {{"]
        for j, key in enumerate(batch):
            r = requests[key]
            if candidate is not None:
                a = candidate["requests"][key]
                require(a["op_id"] == key and a["issue_ordinal"] == 16*i+j and
                        a["packet_id"] == r["packet_id"] and a["position_ids"] == r["position_ids"]
                        and a["ready_predecessor"] == "route_and_prepare" and
                        a["synchronous_predecessor"] == prev and
                        a["release_predecessor"] == last_release, "candidate edge")
                require(a["slot"] == a["landing_offset"] == 0 and a["cart_offset"] is None
                        and a["landing_bytes"] == r["backing_bytes"] and
                        a["lease_id"] == key+".landing" and a["acquire"] == key+".issue" and
                        a["release"] == key+".release" and a["final_use_predecessors"] ==
                        [f"{key}.use.p{p}" for p in r["position_ids"]], "candidate lease")
                if scratch is not None:
                    offset = a["gate_value_scratch"]
                    require(offset in scratch["addresses"] and len(consumers) <= 2,
                            "gate scratch grant")
                    if r["stage"] == "gate":
                        require(offset not in live_rows, "gate scratch still live")
                        live_rows[offset] = r["row_start"]
                    else:
                        require(live_rows.pop(offset, None) == r["row_start"], "gate scratch use")
                    offsets[op[key]] = offset
            cid = ids["consumer"][key, consumers[0]["position_id"], consumers[0]["rank"]]
            source.append(fields(op[key], ids["request"][key], ids["packet"][r["packet_id"]],
                                 ids["lease"][key+".landing"], cid, op[prev.removesuffix(".release")],
                                 r["image_offset"], r["valid_bytes"], r["backing_bytes"],
                                 r["row_start"], int(r["stage"] == "up"), 0, 0) + ",")
            last_release = prev = key + ".release"
        require(not live_rows, "unconsumed gate scratch")
        if candidate is not None:
            g = candidate["expert_boundaries"][i]
            require(g["expert"] == expert and g["gate_drain"] == drain and
                    g["drain_predecessor"] == prev and g["down_predecessor"] == drain
                    and g["completion"] == down, "candidate drain/down")
        source.append("};")
        tail = fields(op[batch[-1]], op[drain], op[drain] if down else 0,
                      op[down] if down else 0, expert, len(consumers))
        initializers.append("{" + prefix + "_uses," + prefix + "_ops," + tail[1:] + ",")
        prev = down or drain
    if candidate is not None:
        require(candidate["combine_predecessor"] == prev, "candidate combine")
    source += [f"static const struct v8x_batch {symbol}_batches[] = {{", *initializers, "};",
               f"static const struct v8x_plan {symbol} = " + "{" + symbol + "_batches," +
               fields(op["route_and_prepare"], op[prev], layer, len(positions), len(groups))[1:] + ";"]
    if scratch is not None:
        source.append(f"static const uint16_t {symbol}_gate_offset[] = {{")
        source.extend(f"[{k}]={offset}," for k, offset in offsets.items())
        source.append("};")
    dictionaries = {kind: {v: k for k, v in table.items()} for kind, table in ids.items()}
    return "\n".join(source) + "\n", dictionaries


def emit(plan, symbol, candidate=None):
    code, ids = lower(plan, symbol, candidate)
    Path(symbol + ".inc").write_text(code)
    Path(symbol + ".ops.json").write_text(json.dumps(ids.pop("op"), indent=1)+"\n")
    Path(symbol + ".ids.json").write_text(json.dumps(ids, indent=1)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("symbol")
    parser.add_argument("--order", type=Path)
    args = parser.parse_args()
    emit(json.loads(args.plan.read_text()), args.symbol,
         json.loads(args.order.read_text()) if args.order else None)
# packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
