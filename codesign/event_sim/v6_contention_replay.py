"""Compare frozen b01 rank traces and project an isolated seam delta."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .v6_pi_lookahead import SplitProbe
from .v6_schedule import _price_pi

BASES = {
    "a12": "consumer/expert/native/signed/value/a12/taper888",
    "body": "prefill/retain/packet/challenge",
}
ORDER = "consumer/expert/native/rank-order"
JOIN = "attention/append/expert-join"
IDENTITY = [0, 1, 2, 3]
LOW_WIRE_PROXY = _price_pi(12544)


def load(path):
    return json.loads(path.read_text())


def work(event):
    return (event["band"], event["shape"]) if "band" in event else tuple(event["args"])


def payload(layer):
    pi = Counter()
    sd = Counter()
    for piece in layer["pi"]:
        pi[piece["key"], piece["band"] % 28] += piece["size"]
    for job in layer["demand_jobs"]:
        sd[job["key"]] += job["sectors"]
    shapes = Counter((work(e)[0] % 28, work(e)[1])
                     for e in layer["events"] if e["kind"] == "consume")
    return pi, sd, shapes


def first_work(clock, start, end):
    return (end-start)//2 if clock.first_work is None else clock.first_work


def row_seam(layer, clocks):
    high, low = (p for p in layer["pi"] if p["band"] == 107)
    prior, = (e for e in layer["events"] if e["kind"] == "consume"
              and work(e)[0] == 106)
    previous = [p for p in layer["pi"] if p["band"] == 106][-1]
    parts = [(p["cart"], p["size"], p["dest"], offset)
             for p, offset in ((low, high["ack"]), (high, high["ack"] + low["size"]))]
    shape = SplitProbe(0, 0, 0, 0).matches(106, parts)
    observed = any(p["head"] >= high["required_head"] and p["end"] <= high["issue"]
                   for p in layer["head_reads"])
    midpoint = (prior["start"] + prior["end"]) // 2
    legal = (shape and work(prior)[1] == "dn6" and observed
             and high["overlap"] == "high" and low["overlap"] == "sync"
             and high["slot"] == low["slot"] != previous["slot"]
             and previous["joined"] <= high["issue"]
             and previous["ack"] == high["ack"] == 642816 and low["ack"] == 669696)
    return dict(eligible=legal, row32_idle=legal and high["finish"] <= midpoint,
                row32_margin=midpoint - high["finish"], high=high, low=low,
                previously_observed=observed, measured_clock_margins={
                    name: prior["start"] + first_work(clock, prior["start"], prior["end"]) - high["finish"]
                    for name, clock in clocks.items()})


def paired(old, new, selector, plane, clocks):
    if (any(old[k] != new[k] for k in ("keys", "first_early", "first_demand",
                                      "early_jobs", "terminal_window", "body_wrap_count"))
            or payload(old) != payload(new)
            or len(old["pi"]) != len(new["pi"])
            or len(old["demand_jobs"]) != len(new["demand_jobs"])):
        raise ValueError("unmatched rank controls")
    perm = new["service_to_logical"]
    if (sorted(perm) != IDENTITY or
            any([old[k][i] for i in perm] != new[k if k != "keys" else "service_keys"]
                for k in ("keys", "depths", "prefix_owners"))):
        raise ValueError("invalid service-to-logical map")
    controller = new["controller_count"] - new["selector_count"] - old["controller_count"]
    gross = old["count"] - new["count"] - controller

    def breakdown(layer):
        # Carry envelopes contain consumer time. Subtract the overlap to
        # close the calendar without classifying opaque intervals as CPU.
        out = Counter()
        for event in layer["events"]:
            out[event["kind"]] += event["end"] - event["start"]
        out["pi_envelopes"] = out.pop("sync") + out.pop("carry")
        carry_work = sum(e["args"][-1] for e in layer["events"] if e["kind"] == "carry")
        out["pi_envelopes"] -= carry_work
        if sum(out.values()) != layer["count"]:
            raise ValueError("unclosed native event partition")
        return dict(out)

    def summary(layer):
        spans = breakdown(layer)
        boundaries = [p for p in layer["pi"] if p["band"] in (0, 27, 28, 55, 56, 83, 84)]
        return dict(count=layer["count"], controller_count=layer["controller_count"],
                    event_count=spans, first_demand=layer["first_demand"],
                    boundaries=boundaries, last_ack=layer["pi"][-1],
                    last_head=layer["head_reads"][-1], wait_groups=layer["wait_groups"],
                    logical_output_keys=layer["keys"],
                    prefix_owners=layer["prefix_owners"])

    pi, sd, _ = payload(old)
    result = dict(logical_keys=old["keys"], logical_depths=old["depths"], permutation=perm,
                  lookup_depths=new["depths"], pi_bytes=sum(pi.values()),
                  pi_requests=len(old["pi"]), demand_sectors=sum(sd.values()),
                  demand_jobs=len(old["demand_jobs"]), gross_saved=gross,
                  selector_count=selector, plane_count=plane, net_saved=gross-selector-plane,
                  control=summary(old), lookup=summary(new))
    if old["layer"] == 11:
        result["seams"] = {"control": row_seam(old, clocks), "lookup": row_seam(new, clocks)}
    return result


def gate_projection(raw_end, read, gain, visibility, retry):
    """Translate one idle gate with a fixed SD calendar and poll cadence."""
    start, end = read
    sample = (start + end) // 2
    if retry <= 0 or visibility < 0:
        raise ValueError("invalid gate sensitivity")
    threshold = raw_end + visibility
    if sample < threshold:
        raise ValueError("baseline gate is short")
    shift = max(0, threshold - (sample - gain))
    retries = (shift + retry - 1) // retry
    scans = [sample - gain + i*retry for i in range(retries+1)]
    return dict(raw_end=raw_end, visible_sample_threshold=threshold,
                original_sample=sample, shifted_samples=scans,
                retry_count=retries, retry_debit=retries*retry,
                net_saved=gain-retries*retry)


def local_clock(consumer, high_end, low_sync, high_join, clock):
    """Repeat the .142 high-join/low-issue max equations for this seam."""
    start, end = consumer
    prefix = first_work(clock, start, end)
    if not 0 < prefix < end-start:
        raise ValueError("checkpoint outside consumer")
    sample = start + prefix
    hit = high_end <= sample
    if not hit:
        return dict(sample=sample, hit=False, saved=-clock.probe)
    high_retired = sample+clock.probe+high_join
    low_len = high_retired+clock.low_to_len
    finish = low_len+LOW_WIRE_PROXY
    consumer_end = high_retired+clock.low_lead+end-sample
    low_retired = max(consumer_end, finish)+clock.low_join
    return dict(sample=sample, hit=True, high_join=high_retired, low_len=low_len,
                low_wire_end=finish, consumer_end=consumer_end, low_join=low_retired,
                saved=end+high_join+(low_sync[1]-low_sync[0])-low_retired)


def checkpoint(trace, variants, clocks, visibility, retry):
    spans = trace["spans"]

    def bracket(prefix):
        span, = ([int(a), int(b)] for a, b, _, label in spans if label.startswith(prefix))
        return span

    high = bracket("L11 B107 · 14336 B")
    low = bracket("L11 B107 · 12544 B")
    consumer = bracket("L11 rank 3 · dn6 · band 106 ·")
    last_ack = [
        [int(a), int(b)] for a, b, _, label in spans if label == "L11 PI join · ACK 777216 B"][-1]
    gate = bracket("L11 Observed HEAD 418")
    raw418 = bracket("L11 HEAD 418 ·")[1]
    raw417 = bracket("L11 HEAD 417 ·")[1]
    b110 = bracket("L11 B110 · ")
    join, = ([int(a), int(b)] for a, b, _, label in spans
             if label == "L11 PI join · ACK 642816 B" and a == consumer[1])
    local = {name: local_clock(consumer, high[1], low, join[1]-join[0], clock)
             for name, clock in clocks.items()}
    candidates = {}
    for name, gain in (variants | {name: row["saved"] for name, row in local.items()}).items():
        projection = gate_projection(raw418, gate, gain, visibility, retry)
        new_read = gate[0]-projection["net_saved"]
        b108 = bracket("L11 B108 · 26880 B")[0]
        before108 = [int((a+b)//2) for a, b, _, label in spans
                     if label == "L11 Observed HEAD 417" and b <= b108][-1]
        projection.update(b110_join=b110[1]-projection["net_saved"],
                          final_ack_time=last_ack[1]-projection["net_saved"],
                          first_b110_read=new_read-projection["retry_debit"],
                          head417_still_visible=(before108-gain >= raw417+visibility))
        candidates[name] = projection
    return dict(high_wire=high, low_sync=low, consumer=consumer,
                local_clocks=local, low_wire_proxy=LOW_WIRE_PROXY,
                original_b110_join=b110[1], original_final_ack=last_ack[1],
                final_ack_bytes=777216, nominal_read=gate, variants=candidates)


def run(root, selector, plane, split_gain, visibility, retry, physical=None):
    physical_path = physical or root / JOIN / "physical/score.json"
    measured = load(physical_path)
    clocks = {name: SplitProbe(**row) for name, row in measured["clocks"].items()}
    if split_gain is None:
        split_gain = round(measured["metrics"]["saved_count"])
    result = {"count_hz": 46875000, "rank": {}, "checkpoint": {}}
    for history, path in BASES.items():
        original = load(root / path / "prices-trace.json")
        lookup = load(root / ORDER / history / "prices-trace.json")
        assert original["id"] == lookup["id"] == "b01" and original["step"] == lookup["step"] == 1
        result["rank"][history] = {
            donor: {i: paired(rows[i], lookup["results"][donor][i], selector, plane, clocks) for i in (2, 11)}
            for donor, rows in original["results"].items()}
        trace = load(root / f"attention/append/calendar/t/signed/trace-{history}-strips.json")
        result["checkpoint"][history] = checkpoint(
            trace, {"review_prior": 7994, "physical_local_delta": split_gain}, clocks, visibility, retry)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="resource-limits evidence directory")
    parser.add_argument("--selector-count", type=int, default=512)
    parser.add_argument("--plane-count", type=int, default=0, help="incremental layer-level output fee")
    parser.add_argument("--split-gain", type=int, help="override isolated local Count saved")
    parser.add_argument("--physical-score", type=Path)
    parser.add_argument("--visibility-count", type=int, default=200)
    parser.add_argument("--retry-period", type=int, default=3142)
    args = parser.parse_args()
    if min(args.selector_count, args.plane_count) < 0:
        parser.error("selector and plane fees must be nonnegative")
    print(json.dumps(run(args.root, args.selector_count, args.plane_count, args.split_gain,
                         args.visibility_count, args.retry_period, args.physical_score), indent=2))


if __name__ == "__main__":
    main()
