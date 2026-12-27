"""Score fixed and measured-feedback SD windows on the same PI calendar.

The guest never has access to the later raw endpoints we report here.
A block's policy sees only its first legal read at each window. Price
the observed transport before attaching any value to a skipped page.
"""
import argparse
import json
from pathlib import Path
from statistics import mean

from ..buffer_feedback import Limit, after
from .window_score import MS, measure

PATTERNS = "jjjjcccj"
BLOCKS = ("fixed8", "ready4", "ready4", "fixed8")
OBSERVE = 2150000
COMPONENTS = ("post", "first_sample", "first_read", "retry", "decision", "other")
TOTALS = (*COMPONENTS, "elapsed", "stage", "stage_and_elapsed", "jobs", "late_windows", "polls")
CALENDAR = dict(controls={}, observe=OBSERVE, pi_ends=[1047420, 2086583])


def block(rows, number, priors):
    state = Limit(8)
    policy = BLOCKS[number]
    result = []
    for pos, (case, mode) in enumerate(zip(rows, PATTERNS, strict=True)):
        feedback = case["feedback"]
        n = state.count
        first = case["polls"][0]
        name = f"w{8*number+pos:02d}"
        ready = first["head"]
        next_state = (after(state, ready, 8, direct=True, probe=4)
                      if policy == "ready4" else Limit(8))
        expected = dict(block=number, position=pos, pattern=mode, policy=policy,
                        issued=n, clean=state.clean, next_n=next_state.count,
                        next_clean=next_state.clean, ready=ready)
        if (case["case"] != name or first["index"] or ready != case["first_head"] or
                any(feedback[k] != v for k, v in expected.items())):
            raise ValueError(f"{name}: controller does not replay from its observations")
        row = measure(case, CALENDAR, issued=n)
        first_width = first["hi"] - first["lo"]
        decision = feedback["decision_count"]
        after_head = case["wall_count"] - case["guest_count"]
        row.update(expected, late_windows=int(ready < n), first_read=first_width,
                   decision=decision, other=after_head-decision,
                   stage_and_elapsed=row["stage"]+row["elapsed"])
        if (min(row[k] for k in COMPONENTS) < 0 or row["late"] < 0 or
                sum(row[k] for k in COMPONENTS) != row["elapsed"]):
            raise ValueError(f"{name}: component timings do not close")
        # Use the old matched length when available. Never silently
        # extrapolate shorter services from a longer list.
        estimates = [p[str(n)] for p in priors[mode].values() if str(n) in p]
        row["forecast_raw"] = mean(p[-1] for p in estimates) if estimates else None
        row["forecast_ready"] = (sum(mean(job)+200 <= OBSERVE for job in zip(*estimates, strict=True))
                                 if estimates else None)
        result.append(row)
        state = next_state
    return result


def compare(outer, inner):
    """Paired fixed minus adaptive. Both arms cover the same source pattern."""
    delta = {k: sum(c[k] for c in outer)-sum(c[k] for c in inner) for k in TOTALS}
    delta["elapsed_ms"] = delta["elapsed"]/MS
    delta["retry_ms"] = delta["retry"]/MS
    delta["break_even_ms_per_omitted_page"] = (
        delta["elapsed_ms"]/delta["jobs"] if delta["jobs"] > 0 else None)
    return delta


def score(capture, prior):
    if (capture["mode"] != "image_c" or not capture["timing_usable"] or not capture["trace_usable"]
            or len(capture["cases"]) != 32):
        raise ValueError("expected 32 complete physical feedback windows")
    cases = capture["cases"]
    blocks = [block(cases[i*8:i*8+8], i, prior["media"]) for i in range(4)]
    if any([(p["cart"], p["bytes"]) for p in row["pages"]] !=
           [(0x03700000+131072*i, 131072) for i in range(len(row["pages"]))] for row in cases):
        raise ValueError("changed landing address")
    totals = [{k: sum(c[k] for c in b) for k in TOTALS} for b in blocks]
    pairs = [compare(blocks[i], blocks[j]) for i, j in ((0,1), (3,2))]
    metrics = {}
    for policy in ("fixed8","ready4"):
        matching = [c for b in blocks for c in b if c["policy"] == policy]
        for k in TOTALS:
            metrics[policy+"_"+k] = sum(c[k] for c in matching)/2
        metrics[policy+"_mean_decision"] = mean(c["decision"] for c in matching)
    for k in (*TOTALS, "elapsed_ms", "retry_ms"):
        metrics["saved_"+k] = mean(p[k] for p in pairs)
    if metrics["saved_jobs"] > 0:
        metrics["break_even_ms_per_omitted_page"] = metrics["saved_elapsed_ms"]/metrics["saved_jobs"]
    rows = [c for b in blocks for c in b]
    known = [c for c in rows if c["forecast_raw"] is not None]
    metrics["prior_lengths"] = len(known)
    metrics["predicted_first_read"] = sum(c["forecast_ready"] == c["ready"] for c in known)
    if known:
        metrics["raw_mae"] = mean(abs(c["forecast_raw"]-c["raw"]) for c in known)
    return dict(units="Count except explicit ms, bytes, counts and identifiers",
                scope="Mean per 8 windows, fixed minus adaptive. Elapsed includes decision, "
                      "excludes stage. Stage plus elapsed excludes the intervening gap. "
                      "No demand computation, no value assigned to omitted pages.",
                metrics=metrics, totals=totals, pairs=pairs, cases=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("prior", type=Path)
    parser.add_argument("--metrics", type=Path)
    args = parser.parse_args()
    scored = score(json.loads(args.capture.read_text()), json.loads(args.prior.read_text()))
    if args.metrics:
        args.metrics.write_text(json.dumps(scored["metrics"], indent=2)+"\n")
    print(json.dumps(scored, indent=2))


if __name__ == "__main__":
    main()
