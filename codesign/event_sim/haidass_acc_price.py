"""Apply Haidass HAC/HAF measurements to four-row commands.

The physical bracket is a bare submission to a drained SP with idle PI.
Application to other placements or concurrent PI remains extrapolation.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from statistics import median

HZ = 46_875_000
ORDER = "ababbabaab"
# K, outputs, weight base, first activation, first sums, first output.
# HAC's operand pointers are constants in benchmarks/n64/haidass_acc/fixture.h.
PLACEMENTS = {
    "s": (512, 64, 6_962_928, 7_507_952, 7_508_976, 7_496_432),
    "w": (512, 224, 6_962_928, 7_507_952, 7_508_976, 7_494_640),
    "m": (512, 192, 7_309_680, 7_507_952, 7_508_976, 7_500_016),
    "l": (1664, 64, 7_359_216, 7_507_952, 7_511_280, 7_511_392),
}
PITCH = 26_880
POLICIES = ("address", "idle", "issue", "hybrid", "barrier", "carry",
            "cached", "dispatch", "neutral", "fast", "slow", "gapless")


@dataclass(frozen=True)
class Receipt:
    setup: int
    total: int
    fastest: int
    slowest: int
    handoff: int


@dataclass(frozen=True)
class Fixture:
    tag: str
    a: Receipt
    b: Receipt


@dataclass(frozen=True)
class Bill:
    setup: int
    command: int
    restore: int
    outside: int
    substituted: bool
    handoff: int

    @property
    def duration(self) -> int:
        return self.setup + self.handoff + self.command + self.restore + self.outside


def _require(valid, error):
    if not valid:
        raise ValueError(error)


def footprint(tag: str) -> dict:
    """Operand traffic only. IMEM and initial DMEM upload are separate."""
    k, outputs, dram, act, sums, out = PLACEMENTS[tag]
    g, n = k // 64, outputs // 32
    return dict(rows=4, k=k, outputs=outputs, dram=dram, act=act, sums=sums,
                out=out, pitch=PITCH, bytes=n*g*1032,
                sp_bytes=n*g*1032 + n*(g+1)*512 + g*16,
                requests=4 + n*(11 + 6*g))


def match(route: dict) -> tuple[str, bool]:
    """Cart origin changes PI pricing, not the SP descriptor list."""
    dims = route["groups"] * 64, route["strips"] * 32
    tag, = (t for t, spec in PLACEMENTS.items() if spec[:2] == dims)
    p = footprint(tag)
    _require(route["operand_bytes"] == p["sp_bytes"], "operand byte count")
    _require(route["scale"] == route["base"] + 1024*route["groups"]*route["strips"],
             "K-major scale plane")
    _require(len(route["rows"]) == 4, "expected four rows")
    same = route["base"] == p["dram"] and all(
        row[field] == p[field] + i*PITCH for i, row in enumerate(route["rows"])
        for field in ("act", "sums", "out"))
    return tag, same


def _gap(c):
    stamp = c["stamp"]
    return (stamp["sp0"] - stamp["setup1"]) % 2**32


def _fixture(tag, plan, cases, clocks, pairs, first, isolated_handoff=None):
    p = footprint(tag)
    _require(plan["arms"] == ORDER and len(cases) == len(ORDER), "warmup order")
    for field, value in p.items():
        if tag != "s" or field not in ("act", "sums", "out", "pitch"):
            _require(plan[field] == value, "wrong " + field)
    for i, (arm, c) in enumerate(zip(ORDER, cases, strict=True)):
        _require((c["id"], c["arm"], c["warmup"], c.get("shape", "s")) ==
                 (i + first, arm, int(i < 2), tag), "HAC identity")
        _require(c["check"]["ok"] == 1 and c["check"]["words"] == 4*p["outputs"], "oracle")
        _require(not any(v for k, v in c["check"].items() if k.endswith("_bad")), "bad bytes")
        io = c["io"]
        idle = io["idle"] if tag == "s" else io["pi0"] | io["pi1"]
        _require(not (idle & 7) and io["before"] & 13 == 1 and io["after"] & 15 == 3, "DMA busy")
        stamp = c["stamp"]
        for key, lo, hi in (("setup", "setup0", "setup1"), ("total", "sp0", "sp1"),
                            ("submit", "sp0", "issued"), ("wait", "issued", "sp1")):
            _require((stamp[hi]-stamp[lo]) % 2**32 == c[key] and 0 < c[key] < 2**31, key)
        _require(c["total"] == c["wait"] + c["submit"], "command closure")
    deltas = [cases[a]["total"]-cases[b]["total"] for a, b in ((2,3), (5,4), (7,6), (8,9))]
    _require(median(deltas) == pairs["median"]["total"] and
             [min(deltas), max(deltas)] == pairs["ranges"]["total"], "paired estimator")
    receipts = []
    for arm in "ab":
        paid = [c for c in cases[2:] if c["arm"] == arm]
        for key in ("setup", "total", "wait", "submit"):
            _require(median(c[key] for c in paid) == clocks[arm][key], "steady " + key)
        totals = [c["total"] for c in paid]
        # Medians of sub-intervals need not sum to the median of total.
        gap = isolated_handoff if tag == "s" else median(_gap(c) for c in paid)
        _require(0 < gap < 2**31, "invalid setup handoff")
        receipts.append(Receipt(ceil(clocks[arm]["setup"]), ceil(clocks[arm]["total"]),
                                min(totals), max(totals), ceil(gap)))
    return Fixture(tag, *receipts)


def collect(hac: dict, haf: dict) -> dict[str, Fixture]:
    """Read verified physical command scores without fitting a slope."""
    for score, name, count in ((hac, "haidass-acc", 10), (haf, "haidass-acc-family", 30)):
        _require(score["target"] == name and score["evidence"] == "MEASURED-PHYS"
                 and score["hz"] == HZ and len(score["cases"]) == count, "score scope")
    # HAC performs a separately priced PI transfer between setup and SP.
    # For a standalone HAC shape, use the pooled idle HAF transition instead.
    gap = median(_gap(c) for c in haf["cases"] if not c["warmup"])
    out = {"s": _fixture("s", hac["plan"], hac["cases"], hac["clocks"], hac["paired"], 0, gap)}
    for i, (tag, plan) in enumerate(zip("wml", haf["plans"], strict=True)):
        _require(plan["shape"] == tag, "plan order")
        out[tag] = _fixture(tag, plan, haf["cases"][10*i:10*(i+1)],
                            haf["clocks"][tag], haf["paired"][tag], 10*i)
    return out


def price(probe: Fixture, arm: str, policy: str, *, same: bool, pi_left: int,
          fallback: int, restore: int, pointer_only: int | None = None) -> Bill:
    """One synchronous CPU+SP reservation. Fallback excludes overlay charges.

    The caller supplies a fixed unaccelerated prediction in no-credit modes
    and the arm's own prior model for hybrid. The CPU cannot relaunch PI.
    """
    _require(policy in POLICIES and arm in ("a", "b"), "unknown policy")
    _require(fallback > 0 and pi_left >= 0 and restore >= 0, "invalid service")
    sampled = getattr(probe, arm)
    setup = sampled.setup
    if policy == "cached" and pointer_only is not None:
        _require(0 < pointer_only <= setup, "missing command parameter upload")
        setup = pointer_only
    if policy == "barrier":
        _require(not pi_left, "PI interlock broken")
    unmatched = policy == "address" and not same
    busy = policy in ("address", "idle", "hybrid") and pi_left > 0
    if unmatched or busy or (policy == "issue" and pi_left > setup + sampled.handoff):
        # The old fallback already includes its 1,000 Count issue allowance.
        return Bill(max(probe.a.setup, probe.b.setup), fallback, restore, 0, False, 0)
    if policy == "neutral" and pi_left:
        return Bill(probe.a.setup, probe.a.total, restore, 0, False, probe.a.handoff)
    command = sampled.total
    if policy in ("fast", "slow"):
        command = sampled.fastest if policy == "fast" else sampled.slowest
    # Submit, operand DMA, arithmetic, final drain and the successful status
    # poll all fall inside total. Never add any of those a second time.
    return Bill(setup, command, restore, 1000 if policy == "dispatch" else 0, True,
                0 if policy == "gapless" else sampled.handoff)
