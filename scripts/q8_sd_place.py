"""Audit resident ABBA swaps of the two experts' down slots or input data.

The file and synthetic runs share a layout and arithmetic check. Only the
former is a console timing sample. All elapsed values are VR4300 Count ticks.
"""
from statistics import mean

import q8_sd_duo as duo
import q8_sd_log as sd

NAMES = ("normal0", "swap1", "swap2", "normal3")
PLAN = ("SDOV,PLACE_PLAN,arms=normal0/swap1/swap2/normal3,a_offset=2448,b_offset=4896,"
        "bands=12,calls_per_band=16,pi=idle,clear=0x80035800")
CROSS_NAMES = ("original0", "cross1", "cross2", "original3")
CROSS_PLACE = PLAN.replace("/".join(NAMES), "/".join(CROSS_NAMES))
CROSS_PLAN = "SDOV,CROSS_PLAN,weights=ordinal,slots=ordinal,input=original/cross,classes=post_sweep"
FACTOR_NAMES = ("aa0", "ab1", "bb2", "ba3", "ba4", "bb5", "ab6", "aa7")
FACTOR_PLACE = PLAN.replace("/".join(NAMES), "/".join(FACTOR_NAMES))
FACTOR_PLAN = "SDOV,FACTOR_PLAN,codes=first,scales=second,weights=both,classes=post_sweep"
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


def _upstream(rows):
    result = {}
    for source in "ab":
        line = next(rows, "")
        prefix = f"SDOV,UPSTREAM,source={source},"
        if not line.startswith(prefix):
            raise ValueError("wrong upstream source")
        r = sd.record("SDOV,UPSTREAM," + line[len(prefix):], "UPSTREAM",
                      "rows gate_nonzero up_nonzero cutoff_negative gated_nonzero "
                      "code_nonzero scale_nonzero cutoff_with_up")
        if (r["rows"] != 512 or not r["cutoff_negative"] <= r["gate_nonzero"] <= 512
                or r["up_nonzero"] > 512 or r["scale_nonzero"] > 16
                or not max(0, r["cutoff_negative"] + r["up_nonzero"] - 512)
                <= r["cutoff_with_up"] <= min(r["cutoff_negative"], r["up_nonzero"])
                or not r["code_nonzero"] <= r["gated_nonzero"]
                <= min(r["gate_nonzero"]-r["cutoff_negative"], r["up_nonzero"]-r["cutoff_with_up"])):
            raise ValueError("inconsistent upstream counts")
        result[source] = r
    return result


def _classes(rows, upstream=None):
    """Counters come from untimed scalar evaluation over 768 rows by 16 blocks."""
    classes, signatures = [], {}
    for weight in "ab":
        for codes, scales in (("aa", "ab", "ba", "bb") if upstream else ("aa", "bb")):
            if upstream:
                header = f"SDOV,FACTOR_CLASS,weights={weight},codes={codes},scales={scales},"
            else:
                header = f"SDOV,CROSS_CLASS,weights={weight},input={codes},"
            line = next(rows, "")
            if not line.startswith(header):
                raise ValueError("incorrect operand class order")
            keys = "code_count code_zero scale_count" if upstream else "codes code_zero scales"
            r = sd.record("SDOV,CROSS_CLASS," + line[len(header):], "CROSS_CLASS", keys +
                          " scale_zero scale_pow2 dots dot_zero dot_pow2 weight_pow2 "
                          "mul_zero mul_pow2 term_zero term_pow2 acc_zero logit_zero")
            dims = (r["code_count"], r["scale_count"]) if upstream else (r["codes"], r["scales"])
            if dims != (512, 16) or r["dots"] != 12288:
                raise ValueError("wrong crossed operand dimensions")
            if (r["code_zero"] > 512 or r["scale_zero"] + r["scale_pow2"] > 16
                    or r["weight_pow2"] > 12288 or r["logit_zero"] > 768
                    or not r["logit_zero"] <= r["acc_zero"] <= 12288
                    or any(r[k+"_zero"] + r[k+"_pow2"] > 12288 for k in ("dot", "mul", "term"))
                    or r["term_zero"] < max(r["dot_zero"], r["mul_zero"])
                    or r["mul_zero"] < r["scale_zero"]*768):
                raise ValueError("inconsistent scalar contribution counts")
            # Changing the scale does not change the signed dot. Changing
            # the codes does not change the two-scale product.
            checks = {("codes", codes): r["code_zero"],
                      ("scales", scales): (r["scale_zero"], r["scale_pow2"]),
                      ("weights", weight): r["weight_pow2"],
                      ("dots", weight, codes): (r["dot_zero"], r["dot_pow2"]),
                      ("mul", weight, scales): (r["mul_zero"], r["mul_pow2"])}
            if any(signatures.setdefault(k, v) != v for k, v in checks.items()):
                raise ValueError("operand class changed across pairings")
            if upstream:
                if (upstream[codes]["code_nonzero"] != 512-r["code_zero"] or
                        upstream[scales]["scale_nonzero"] != 16-r["scale_zero"]):
                    raise ValueError("class disagrees with prepared input")
                if r["code_zero"] == 512 and r["dot_zero"] != 12288:
                    raise ValueError("nonzero dot on all-zero codes")
                if r["term_zero"] == 12288 and (r["acc_zero"], r["logit_zero"]) != (12288, 768):
                    raise ValueError("nonzero accumulation from all-zero terms")
                classes.append(dict(weights=weight, codes=codes, scales=scales, **r))
            else:
                classes.append(dict(weights=weight, input=codes, **r))
    return classes


def _case(rows, name, winners, crossed, factor):
    swap = int(name.startswith("swap"))
    cross = int(name.startswith("cross"))
    _expect(rows, f"SDOV,PLACE_CASE,case={name},swap={swap},bands=24,calls=384")
    if crossed:
        _expect(rows, f"SDOV,CROSS_CASE,case={name},cross={cross}")
    if factor:
        selectors = f",codes={name[0]},scales={name[1]}"
        _expect(rows, f"SDOV,FACTOR_CASE,case={name}{selectors}")
    bands, totals = [], [0, 0]
    for expert in range(2):
        operand = "ab"[expert ^ cross]
        for band in range(16, 28):
            keys = "case expert band slot lo hi winner bad" + (" input" if crossed else "")
            line = next(rows, "")
            if factor:
                if not line.endswith(selectors):
                    raise ValueError("wrong down codes or scales")
                line = line[:-len(selectors)]
            r = sd.record(line, "PLACE_BAND", keys)
            if (r["case"], r["expert"], r["band"], r["slot"]) != (name, expert, band, expert ^ swap):
                raise ValueError("wrong expert, down band or operand slot")
            if crossed and r["input"] != operand:
                raise ValueError("wrong crossed input")
            key = (expert, name[:2] if factor else operand, band)
            if r["bad"] or r["winner"] >= 64 or winners.setdefault(key, r["winner"]) != r["winner"]:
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
    result = dict(case=name, swap=swap, bands=bands, a=totals[0], b=totals[1],
                  timed_count=sum(totals), elapsed_count=last, inter_band_count=last-sum(totals))
    if crossed:
        result["cross"] = cross
    if factor:
        result.update(codes=name[0], scales=name[1])
    return result


def _effects(cases, expert):
    result = {}
    for pair in ("aa", "ab", "ba", "bb"):
        x, y = (c[expert] for c in cases if c["case"][:2] == pair)
        result[pair] = mean([x, y])
        result[pair+"_spread"] = abs(x-y)
    result.update(ab_minus_aa=result["ab"]-result["aa"], ba_minus_aa=result["ba"]-result["aa"],
                  bb_minus_aa=result["bb"]-result["aa"],
                  interaction=result["bb"]-result["ba"]-result["ab"]+result["aa"])
    return result


def verify(lines, *, crossed=False, factor=False):
    rows = iter(lines)
    plans = (CROSS_PLACE, CROSS_PLAN) if crossed else (PLAN,)
    if factor:
        plans = (FACTOR_PLACE, FACTOR_PLAN)
    for header in (sd.BOOT, sd.EXTENT_PLAN, sd.WINDOW, *plans):
        _expect(rows, header)
    checks = []
    if lines[3+len(plans)].startswith("SDOV,SLICE_PREFLIGHT,"):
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
    names = FACTOR_NAMES if factor else CROSS_NAMES if crossed else NAMES
    cases = [_case(rows, name, winners, crossed, factor) for name in names]
    extra = {}
    if factor:
        extra["upstream"] = _upstream(rows)
    if crossed or factor:
        extra["classes"] = _classes(rows, extra.get("upstream"))
    if fallback:
        _expect(rows, f"SDOV,PLACE_SMOKE,cases={len(cases)},errors=0")
    terminal = sd.END if factor else sd.JOIN_END
    if list(rows) != [sd.FALLBACK if fallback else terminal]:
        raise ValueError("unexpected placement terminal")
    if fallback:
        return dict(mode="fallback", reason=reason, timing_usable=False, smoke_cases=len(cases),
                    logits=len(cases)*24*64, layout=layout, **extra)
    summary = {}
    base, alt = ("original", "cross") if crossed else ("normal", "swap")
    for expert in ("a", "b"):
        if factor:
            summary[expert] = _effects(cases, expert)
            continue
        x, y = ([c[expert] for c in cases if c[alt] == flag] for flag in (0, 1))
        summary[expert] = {base: mean(x), alt: mean(y), f"{alt}_minus_{base}": mean(y)-mean(x),
                           base+"_spread": abs(x[1]-x[0]), alt+"_spread": abs(y[1]-y[0])}
    return dict(mode="image_c", timing_usable=True, preflight=checks, files=sources, layout=layout,
                cases=cases, summary=summary, logits=len(cases)*24*64, **extra)
