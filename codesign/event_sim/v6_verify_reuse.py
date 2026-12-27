"""Price exact v6 verification on Flux against the accepted resource frontier."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import runpy
import sys

from . import v6_horizon as horizon
from . import v6_prefix_depth as depth
from . import v6_rate_frontier as rate
from .v6_trace import read_trace

STOP = (1, 7)
PAGE_BYTES = rate.PAGE * 512
FRONTIER_INPUTS = (
    "resident-history-integration/replay.json", "resident-history-target-gap/score.json",
    "pi-full-resident-measured/comparison.json", "chain-all-hot-measured/comparison.json",
    "chain-resident-measured/comparison.json", "console-cycle-20261227/search/depth/search.json",
)


@dataclass(frozen=True)
class Block:
    start: int
    useful: int
    rejected: int


def suffix_draft(committed, limit):
    """Continue the longest, most recent suffix with a known continuation."""
    end = len(committed)
    for size in range(min(4, end - 1), 0, -1):
        suffix = committed[-size:]
        for start in range(end - size - 1, -1, -1):
            after = start + size
            if committed[start:after] == suffix:
                return tuple(committed[after:min(end, after + limit)])
    return ()


def verify(seq, width, proposer=suffix_draft):
    """Only consult a route-bearing row once its exact prefix is verified."""
    if not 1 <= width <= 4 or len(seq) < 2:
        raise ValueError("expected width 1–4 and a prefill plus decode")
    committed = [seq[0].input_id, seq[0].next_id]
    start = 1
    while start < len(seq):
        draft = proposer(committed, width - 1) if width > 1 else ()
        if len(draft) >= width or any(token in STOP for token in draft):
            raise ValueError("invalid draft")
        pos = start
        while True:
            row = seq[pos]
            if row.input_id != committed[-1]:
                raise ValueError("verification prefix mismatch")
            committed.append(row.next_id)
            used = pos - start
            if used == len(draft) or row.next_id in STOP or draft[used] != row.next_id:
                break
            pos += 1
            if pos == len(seq):
                raise ValueError("history ended on a matching nonterminal draft")
        useful = pos - start + 1
        yield Block(start, useful, len(draft) + 1 - useful)
        start = pos + 1
    if committed[2:] != [row.next_id for row in seq[1:]] or committed[-1] not in STOP:
        raise ValueError("commits differ from complete greedy history")


def oracle(seq, width):
    for start in range(1, len(seq), width):
        yield Block(start, min(width, len(seq) - start), 0)


def fold_prefixes(prompts, weights):
    """Replay the two frozen page policies on the known branch only."""
    for name, seq in prompts.items():
        tables = depth.Tables([rows for key, rows in prompts.items() if key != name], weights)
        programs = tables.programs
        menus = list(programs.rows(seq))
        orders = list(tables.causal(seq))
        policies = {}
        pinned = Counter((i, v // 2) for i, v in programs.order[:horizon.PINS])
        policies["pin69"] = ([pinned] * (len(seq) - 1), 0, 0)
        for label, method, slots in (("fixed4", "static", 0), ("retained4", "blend_pair", 63)):
            old = [horizon.token_plan(programs.order, menu, method, slots) for menu in menus]
            prefix = []
            for order, plan in zip(orders, old, strict=True):
                warm = depth.warm_pages(programs, plan, bool(slots))
                rows = [depth.slate(layer, pins, 4)[1]
                        for layer, pins in zip(order, warm, strict=True)]
                prefix.append({(i, k): rows[i][k]
                               for i, keys in enumerate(rows) for k in range(len(keys))})
            retained = 0
            if slots:
                terminal = horizon.allocate(programs.order, programs.terminal[method], slots)[1]
                retained = sum(horizon.retained(old, terminal, slots)[0])
            policies[label] = (prefix, horizon.WIDTH * rate.LAYERS * len(old), retained)
        yield name, seq, policies


def block_cost(seq, block, policies, expert_bytes):
    """Within a call, read each known expert once, with its first-use prefix."""
    first = {}
    for pos in range(block.start, block.start + block.useful):
        for layer, keys in enumerate(seq[pos].layers):
            for key in keys:
                first.setdefault((layer, key), pos - 1)
    # At <= 4 positions, at most 16/24 keys/layer, so the disjoint endpoint fits.
    extra = block.rejected * rate.LAYERS * rate.TOP
    reads = {"cold": len(first) * expert_bytes}
    for label, (prefix, _, _) in policies.items():
        reads[label] = sum(expert_bytes - PAGE_BYTES * prefix[pos].get(expert, 0)
                           for expert, pos in first.items())
    return len(first), extra, reads


def accumulate(seq, blocks, policies, expert_bytes):
    totals = Counter()
    reads = Counter()
    for block in blocks:
        known, extra, demand = block_cost(seq, block, policies, expert_bytes)
        totals.update(calls=1, useful=block.useful, rejected=block.rejected,
                      proposed=block.useful + block.rejected - 1, accepted=block.useful - 1,
                      one_row_calls=int(block.useful + block.rejected == 1),
                      known_experts=known, extra_experts=extra)
        reads.update(demand)
    return totals, reads


def price(totals, reads, paid, calibration):
    useful, calls = totals["useful"], totals["calls"]
    rows = useful + totals["rejected"]
    head, expert = calibration["head"], calibration["expert"]
    expert_uses = rate.LAYERS * rate.TOP
    bundle = expert["pi_bytes"] // expert_uses
    result = {"counts": dict(totals), "modes": {}}
    for label, extra in (("all_overlap", 0), ("zero_overlap", totals["extra_experts"])):
        union = totals["known_experts"] + extra
        cold_reads = {key: (value + extra * bundle) / useful for key, value in reads.items()}
        sd = {key: {"demand_bytes": value, "post_bytes": paid[key][0] / useful,
                    "retention_bytes": paid[key][1] / useful,
                    "total_bytes": value + sum(paid[key]) / useful}
              for key, value in cold_reads.items()}
        sd["cart_resident"] = dict(demand_bytes=0, post_bytes=0, retention_bytes=0, total_bytes=0)
        priced = {"sd_per_useful": sd, "contexts": {}, "expert_union_per_useful": union / useful}
        result["modes"][label] = priced
        for context, baseline in calibration["contexts"].items():
            body = baseline["body"]
            pi = dict(head=head["pi_bytes"] * calls / useful,
                      body=body["pi_bytes"] * calls / useful, expert=union * bundle / useful,
                      embedding=baseline["embedding_pi_bytes"] * rows / useful)
            traffic = sum(pi.values())
            serial = baseline["remaining_serial_proxy_ms"] * rows / useful
            full = baseline["scalable_compute_proxy_ms"] * rows / useful
            generous = ((body["zero_pi_ms"] + head["consumer_ms"]) * calls +
                        expert["consumer_ms"] * union / expert_uses) / useful
            def targets(work):
                return {target: dict(rate.frontier(work, serial, traffic, calibration["pi_mb_s"],
                                                   target),
                                     remaining_compute_ms=max(0, work + serial - target))
                        for target in rate.TARGETS}
            priced["contexts"][context] = dict(pi_per_useful=pi, pi_total_bytes=traffic,
                                               full=targets(full), generous=targets(generous))
    return result


def run(prompts, calibration, weights):
    if len(prompts) != 7 or sum(len(seq) - 1 for seq in prompts.values()) != calibration["tokens"]:
        raise ValueError("expected frozen seven-prompt history")
    results = {}
    fold_counts = {}
    compulsory = {}
    paid = {"cold": [0, 0], "pin69": [0, 0], "fixed4": [0, 0], "retained4": [0, 0]}
    bundle = calibration["expert"]["pi_bytes"] // (rate.LAYERS * rate.TOP)
    for name, seq, policies in fold_prefixes(prompts, weights):
        for label, (_, post, retained) in policies.items():
            paid[label][0] += post * PAGE_BYTES
            paid[label][1] += retained * PAGE_BYTES
        fold_counts[name] = {}
        compulsory[name] = len({(i, k) for row in seq[1:]
                                for i, keys in enumerate(row.layers) for k in keys}) * bundle
        for width in (1, 2, 3, 4):
            for label, generator in (("oracle", oracle), ("suffix", verify)):
                if width == 1 and label == "suffix":
                    continue
                key = f"{label}{width}"
                totals, reads = accumulate(seq, generator(seq, width), policies, bundle)
                all_totals, all_reads = results.setdefault(key, (Counter(), Counter()))
                all_totals.update(totals)
                all_reads.update(reads)
                fold_counts[name][key] = dict(totals)
    report = {key: price(totals, reads, paid, calibration)
              for key, (totals, reads) in results.items()}
    baseline = report["oracle1"]["modes"]["all_overlap"]
    for label, expected in calibration["depth"].items():
        sd = baseline["sd_per_useful"][label + "4"]
        if abs(sd["total_bytes"] - expected["sd_bytes_per_token"]) > 1e-5:
            raise ValueError(f"{label} does not reproduce the accepted depth traffic")
    return {"prompts": fold_counts, "cold_unbounded_cache_bytes_per_prompt": compulsory,
            "arms": report, "calibration": calibration}


def evaluate(stream, observations, arguments):
    if arguments:
        raise ValueError("unexpected flight arguments")
    arms, _ = read_trace(stream)
    print(json.dumps(run(arms[8, "free"], **observations), indent=2, allow_nan=False))


def inputs(root):
    sources = [json.loads((root / name).read_text()) for name in FRONTIER_INPUTS]
    return {"calibration": rate.calculate(*sources), "weights": sources[-1]["weights"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence_root", type=Path)
    args = parser.parse_args()
    cli = args.evidence_root / "console-cycle-20261227/search/flight.py"
    entry = runpy.run_path(str(cli))["main"]
    driver = entry.__globals__
    driver["BOOT"] = driver["BOOT"].replace("v6_discovery", "v6_verify_reuse")
    driver["search"] = sys.modules["__main__"]
    sys.modules[__spec__.name] = sys.modules["__main__"]
    sys.argv[1:] = []
    entry()


if __name__ == "__main__":
    main()
