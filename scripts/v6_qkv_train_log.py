"""Check V6QT and V6QTS from Q0/V0 ready to all outputs and O0 joined."""
from collections import deque
from functools import partial

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from sc64_trace import MASK
from v6_k3_stripe_log import PROFILE, _read


END = "V6QT,END,mode=image_c,cases=10,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
BOOT = dict(build="v6qt28", memory=8388608, schema=1, cases=10)
PLAN = dict(arms="lttltlltlt", diag_first=8, layer=3, live=34, qk=16, v=4, groups=8, lens=24, bytes=611328)
CASE = "id arm diag start end lens bytes qk_mask v_mask o_ready v1_hit v3_hit"
SCHEDULED_END = "V6QTS,END,mode=image_c,cases=20,errors=0,restored=1"
SCHEDULED_FALLBACK = SCHEDULED_END.replace("image_c", "fallback")
SCHEDULED_BOOT = dict(BOOT, build="v6qts28", cases=20)
SCHEDULED_PLAN = dict(arms="llllllllttttttttlltt", impls="bssbsbbsbssbsbbsbsbs", diag_first=16,
                      layer=3, live=34, qk=16, v=4, groups=8, lens=24, bytes=611328)
SCHEDULED_CASE = CASE.replace("arm diag", "arm impl diag")
PI = "id seq band off src dst bytes wr open len join idle clear status ready"
CHECK = "id raw_bad qk_bad v_bad bytes_bad guard_bad dmem_bad ok"
LANDING = (0x28ab80, 0x64ff00, 0x27df00, 0x477f00)
ORDERS = {
    "l": (1, 2, 3, 4, 4, 5, 6, 7, 8, 9, 9, 10, 11, 12, 13, 13, 14, 15, 17, 17, 18, 19, 19, 20),
    "t": (17, 1, 2, 3, 4, 17, 18, 4, 5, 6, 7, 8, 19, 9, 9, 10, 11, 19, 12, 13, 13, 14, 15, 20),
}


def geometry(arm):
    """Recover the cuts from the contiguous ROM and 128 KiB page boundaries."""
    seen = set()
    for seq, b in enumerate(ORDERS[arm]):
        value = 16 <= b < 20
        size = 52224 if value else 28416
        base = 0x100a0000 + min(b, 16)*28416 + max(0, b-16)*52224
        dst = LANDING[b % 4 if value or arm == "l" else 0]
        split = 0x20000 - base % 0x20000
        pieces = [(0, size)]
        if split < size:
            pieces = [(0, split), (split, size-split)]
            if b in (9, 17):
                pieces.reverse()
        index = int(b in seen)
        off, n = pieces[index]
        seen.add(b)
        yield dict(seq=seq, band=b, off=off, src=base+off, dst=dst+off,
                   bytes=n, wr=n-1, ready=int(index+1 == len(pieces)))


def timeline(c, pi, qk, v):
    """Order CPU observations. An initial busy status is legal at a blocking join."""
    def span(row):
        return [row["lo"], row["hi"]]

    def launch(p):
        return [p["open"], p["len"]]

    def finish(p):
        return [p["join"], p["idle"], p["clear"]]

    order = [c["start"]]
    if c["arm"] == "l":
        # The first cut of each Q/K band brackets the prior band's
        # consumption. Any second cut must finish before this band is used.
        for j, p in enumerate(pi[:18]):
            order += launch(p)
            if j == 0 or pi[j-1]["band"] != p["band"]:
                order += span(qk[p["band"]-1])
            order += finish(p)
        order += span(qk[15])
        for x, first, hit in zip(v, (18, 20, 21, 23), (c["v1_hit"], 0, c["v3_hit"], 0)):
            p = pi[first]
            order += launch(p) + [x["lo"]]
            # V.work sums two stripe brackets. The individual endpoints
            # and a busy midpoint probe are absent. Exclude at least the
            # logged join-to-LEN interval on a hit and the final copy.
            limit = (x["hi"]-x["lo"]) & MASK
            if hit:
                if p["status"] & 3:
                    raise ValueError("V6QT busy checkpoint cannot retire the first cut")
                order += finish(p) + launch(pi[first+1])
                limit -= (pi[first+1]["len"]-p["join"]) & MASK
            if not 0 < x["work"] < limit:
                raise ValueError("V6QT impossible control V work")
            order.append(x["hi"])
            if not hit:
                order += finish(p)
                if not p["ready"]:
                    order += launch(pi[first+1])
            if not p["ready"]:
                order += finish(pi[first+1])
    else:
        for j, p in enumerate(pi):
            x = v[j//6]
            order += launch(p)
            if j % 6 == 0:
                order.append(x["lo"])
            order += finish(p)
            # Q0 was prejoined. Each later Q/K reuses its landing only
            # after the previous complete band has been consumed.
            if j == 0:
                order += span(qk[0])
            if p["ready"] and p["band"] < 16:
                order += span(qk[p["band"]])
            if j % 6 == 5:
                order.append(x["hi"])
                # Six group intervals are summed, but their individual
                # endpoints are absent. Check the enclosing PI windows.
                limit = (pi[j-5]["join"]-x["lo"]) & MASK
                limit += sum((q["join"]-q["len"]) & MASK for q in pi[j-4:j+1])
                if not 0 < x["work"] < limit:
                    raise ValueError("V6QT impossible grouped V work")
    order.append(c["end"])
    clocks = [(t-c["start"]) & MASK for t in order]
    if any(a >= b for a, b in zip(clocks, clocks[1:])):
        raise ValueError(f"V6QT landing or Count order at {c['id']}")


def diagnostic_rows(rows, prefix, case, schedule, *, after=()):
    """Check the common wire format and all packet addresses before ordering the clocks."""
    if not case["diag"]:
        return [], [], []
    i = case["id"]
    read = partial(_read, prefix=prefix)
    pi = []
    train = list(geometry(schedule))
    for packet in (*train, *after):
        part = read(rows, "PI", PI)
        if part["id"] != i or not packet.items() <= part.items() or part["status"] & 4:
            raise ValueError(f"wrong {prefix} cut or status at {i}/{packet['seq']}")
        pi.append(part)
    qk = [read(rows, "QK", "id band lo hi") for _ in range(16)]
    v = [read(rows, "V", "id band lo hi work") for _ in range(4)]
    if any((x["id"], x["band"]) != (i, b) for b, x in enumerate(qk+v)):
        raise ValueError(f"wrong {prefix} diagnostic bands at {i}")
    return pi, qk, v


def diagnostics(rows, prefix, case, schedule, *, after=()):
    pi, qk, v = diagnostic_rows(rows, prefix, case, schedule, after=after)
    if case["diag"]:
        timeline(dict(case, arm=schedule), pi[:len(ORDERS[schedule])], qk, v)
    return pi, qk, v


def verify(lines, *, scheduled=False):
    prefix = "V6QTS" if scheduled else "V6QT"
    expected_boot, expected_plan = (SCHEDULED_BOOT, SCHEDULED_PLAN) if scheduled else (BOOT, PLAN)
    read = partial(_read, prefix=prefix)
    rows = deque(lines)
    image, mode, supported = image_profile(rows, prefix)
    boot, plan = read(rows, "BOOT", " ".join(expected_boot)), read(rows, "PLAN", " ".join(expected_plan))
    if boot != expected_boot or plan != expected_plan:
        raise ValueError(f"wrong {prefix} build or plan")
    profiles, cases = [], []
    for i, arm in enumerate(plan["arms"]):
        p = read(rows, "PROFILE", PROFILE)
        check_profile(dict(p, **{"pass": p["id"]}), image, i)
        c = read(rows, "CASE", SCHEDULED_CASE if scheduled else CASE)
        diag = i >= plan["diag_first"]
        total = (c["end"]-c["start"]) & MASK
        expected = dict(id=i, arm=arm, diag=int(diag), lens=24, bytes=611328,
                        qk_mask=0xffff, v_mask=15, o_ready=1)
        if scheduled:
            expected["impl"] = plan["impls"][i]
        if (not expected.items() <= c.items() or max(c["v1_hit"], c["v3_hit"]) > int(arm == "l")
                or not 0 < total < p["window"] < 2**31
                or cases and not 0 < (c["start"]-cases[-1]["end"]) & MASK < 2**31):
            raise ValueError(f"wrong {prefix} case, masks, timing or prejoin at {i}")
        pi, qk, v = diagnostics(rows, prefix, c, arm)
        check = read(rows, "CHECK", CHECK)
        if check != dict(id=i, raw_bad=0, qk_bad=0, v_bad=0, bytes_bad=0, guard_bad=0, dmem_bad=0, ok=1):
            raise ValueError(f"{prefix} output, transport or guard failure at {i}")
        cases.append(dict(c, total=total, pi=pi, qk=qk, v=v, check=check))
        profiles.append(p)
    end, fallback = (SCHEDULED_END, SCHEDULED_FALLBACK) if scheduled else (END, FALLBACK)
    terminal = end if supported else fallback
    if list(rows) != [terminal]:
        raise ValueError(f"incomplete or extra {prefix} records")
    return dict(image=image, mode=mode, boot=boot, plan=plan, profiles=profiles, cases=cases,
                measured_ids=list(range(plan["diag_first"])), diagnostic_ids=list(range(plan["diag_first"], boot["cases"])),
                terminal=terminal, timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.216
# V6QTS · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.225
# V6QO · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.231
# V6QL · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.240
# V6QC · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.254
