"""Audit a resident ABBA swap of the two experts' down codes and scales.

The file and synthetic runs share a layout and arithmetic check. Only the
former is a console timing sample. All elapsed values are VR4300 Count ticks.
"""
from statistics import mean

import q8_sd_duo as duo
import q8_sd_log as sd

NAMES = ("normal0", "swap1", "swap2", "normal3")
PLAN = ("SDOV,PLACE_PLAN,arms=normal0/swap1/swap2/normal3,a_offset=2448,b_offset=4896,"
        "bands=12,calls_per_band=16,pi=idle,clear=0x80035800")
# Fixed by the linked image. Weight buffers are allocated separately at boot.
LINK = dict(code_a=0x800621a0, scale_a=0x800625a0, code_b=0x80062de0, scale_b=0x800631e0,
            logits_a=0x8005d9e8, logits_b=0x8005f5e8)
PREP = "SDOV,PLACE_PREP,experts=2,pairs=1024,blocks=32,bad=0"


def _expect(rows, expected):
    if next(rows, "") != expected:
        raise ValueError(f"expected {expected}")


def _layout(rows, source):
    header = f"SDOV,PLACE_LAYOUT,source={source},"
    line = next(rows, "")
    if not line.startswith(header):
        raise ValueError("wrong placement source")
    addresses = sd.record("SDOV,PLACE_LAYOUT," + line[len(header):], "PLACE_LAYOUT",
                          "code_a scale_a code_b scale_b weights_a weights_b logits_a logits_b")
    if any(addresses[k] != v for k, v in LINK.items()):
        raise ValueError("operand or logit slot differs from linked image")
    a, b = addresses["weights_a"], addresses["weights_b"]
    size = 2448 * 512
    if (a | b) & 4095 or abs(a-b) < size + 32 or min(a, b)-16 < LINK["scale_b"]+64 or (
            max(a, b)+size+16 > 0x80800000):
        raise ValueError("unusable guarded weight destinations")
    return addresses


def _case(rows, name, winners):
    swap = int(name.startswith("swap"))
    _expect(rows, f"SDOV,PLACE_CASE,case={name},swap={swap},bands=24,calls=384")
    bands, totals = [], [0, 0]
    for expert in range(2):
        for band in range(16, 28):
            r = sd.record(next(rows, ""), "PLACE_BAND", "case expert band slot lo hi winner bad")
            if (r["case"], r["expert"], r["band"], r["slot"]) != (name, expert, band, expert ^ swap):
                raise ValueError("wrong expert, down band or operand slot")
            if r["bad"] or r["winner"] >= 64 or winners.setdefault((expert, band), r["winner"]) != r["winner"]:
                raise ValueError("invalid or changed local winner")
            if not bands:
                start, last = r["lo"], 0
            lo, hi = ((r[k]-start) & sd.MASK for k in ("lo", "hi"))
            if not last <= lo < hi < 1 << 31:
                raise ValueError("overlapping or reversed placement brackets")
            last = hi
            totals[expert] += hi-lo
            bands.append(dict(**r, count=hi-lo))
    _expect(rows, f"SDOV,PLACE_END,case={name},operand_bad=0,logit_bad=0,payload_bad=0,"
                  "guard_bad=0,pi_idle=1,errors=0")
    return dict(case=name, swap=swap, bands=bands, a=totals[0], b=totals[1],
                timed_count=sum(totals), elapsed_count=last, inter_band_count=last-sum(totals))


def verify(lines):
    rows = iter(lines)
    for header in (sd.BOOT, sd.EXTENT_PLAN, sd.WINDOW, PLAN):
        _expect(rows, header)
    checks = []
    if lines[4].startswith("SDOV,SLICE_PREFLIGHT,"):
        checks = duo._preflight(rows, gated=True)
    fallback = lines[-1] == sd.FALLBACK
    sources = []
    if fallback:
        if checks and checks[-1]["whole"]:
            _expect(rows, "SDOV,SLICE_UNSUPPORTED,reason=identical_descriptor,jobs=" +
                    str(checks[-1]["whole"]))
            expected = "identical_descriptor"
        elif checks and not checks[-1]["checked"]:
            expected = "gated_window_unavailable"
        else:
            expected = None
        reason = sd.record(next(rows, ""), "UNSUPPORTED", "reason")["reason"]
        if expected is not None:
            if reason != expected:
                raise ValueError("unsupported placement reason disagrees with preflight")
        else:
            if reason not in sd.REASONS or (checks and reason != "file_close"):
                raise ValueError("invalid placement fallback")
            for line in [sd.RSP_RAW]*3 + [sd.CACHE_SMOKE, duo.GATE_SMOKE, sd.RSP_SMOKE]:
                _expect(rows, line)
        if reason != "sc64_signature":
            if list(rows) != [sd.FALLBACK]:
                raise ValueError("unexpected timing rows in unsupported placement")
            return dict(mode="fallback", reason=reason, timing_usable=False, preflight=checks)
    elif not checks or not checks[-1]["checked"] or checks[-1]["whole"]:
        raise ValueError("unverified second window")
    layout = _layout(rows, "synthetic" if fallback else "file")
    if not fallback:
        for i, offset in enumerate((2448, 4896)):
            r = sd.record(next(rows, ""), "PLACE_SOURCE", "expert offset lba sectors")
            if ((r["expert"], r["offset"], r["sectors"]) != (i, offset, 2448)
                    or not offset < r["lba"] <= 2**32-2448
                    or (i and r["lba"] != sources[0]["lba"]+2448)):
                raise ValueError("incorrect placement extent")
            sources.append(r)
    _expect(rows, PREP)
    winners = {}
    cases = [_case(rows, name, winners) for name in NAMES]
    if fallback:
        _expect(rows, "SDOV,PLACE_SMOKE,cases=4,errors=0")
    if list(rows) != [sd.FALLBACK if fallback else sd.JOIN_END]:
        raise ValueError("unexpected placement terminal")
    if fallback:
        return dict(mode="fallback", reason=reason, timing_usable=False, smoke_cases=len(cases),
                    logits=len(cases)*24*64, layout=layout)
    summary = {}
    for expert in ("a", "b"):
        normal, swap = ([c[expert] for c in cases if c["swap"] == flag] for flag in (0, 1))
        summary[expert] = dict(normal=mean(normal), swap=mean(swap),
                               swap_minus_normal=mean(swap)-mean(normal),
                               normal_spread=abs(normal[1]-normal[0]), swap_spread=abs(swap[1]-swap[0]))
    return dict(mode="image_c", timing_usable=True, preflight=checks, files=sources, layout=layout,
                cases=cases, summary=summary, logits=len(cases)*24*64)
