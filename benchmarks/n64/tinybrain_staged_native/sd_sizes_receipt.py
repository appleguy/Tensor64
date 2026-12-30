"""TBZS size service. Seen is an observation, including any preceding PI gap."""
import re

END = "TBZS,END,phase=4,drain=1,release=1"
NO_CART = "TBZS,NO_CART,issued=0"
ECHO = 0x80400000
HEX = {"echo", "last", "off", "pre", "after", "boot"}
PI = ("cache", "arm", "pi", "ack", "restore")


def _row(line, kind, fields):
    keys = fields.split()
    hex_fields = HEX if kind == "JOB" else HEX - {"after"}
    pattern = "TBZS," + kind + "".join(
        f",{k}=" + ("([0-9a-f]{8})" if k in hex_fields else "([0-9]+)") for k in keys)
    match = re.fullmatch(pattern, line)
    if not match:
        raise ValueError(f"TBZS malformed {kind}")
    row = {k: int(v, 16 if k in hex_fields else 10) for k, v in zip(keys, match.groups(), strict=True)}
    if max(row.values()) >= 2**32:
        raise ValueError("TBZS counter range")
    return row


def _arm(row, count):
    final = (count << 16) | count
    if (row["echo"] != ECHO or row["last"] != ECHO | final or row["off"] != final
            or row["diff"] or not 0 < row["wait"] < row["wall"]
            or row["settle"] < 234375 or row["wall"] + row["settle"] > row["total"]):
        raise ValueError("TBZS rate, comparison, drain or settlement")


def _check_jobs(a, gap=None):
    jobs, policy = a["jobs"], a["policy"]
    elapsed = a["wait"]
    head = done = seen = post = 0
    for k, j in enumerate(jobs):
        limit = k | 3
        tail = (k if policy == 0 else min(k+1, limit) if policy == 3 else limit) + 1
        if not (j["i"] == a["i"] and j["k"] == k and post <= j["start"] < j["post"]
                <= j["low"] <= j["seen"] < j["done"] <= a["wall"] and seen <= j["seen"]
                and all(j[f] for f in PI)):
            raise ValueError("TBZS job sequence or ready observation")
        if (policy == 0 or k % 4 == 0) and j["start"] < done:
            raise ValueError("TBZS premature page reuse")
        if gap is not None:
            if k % 4 and j["start"] < seen + gap:
                raise ValueError("TBZG follower issued before HEAD plus gap")
            if jobs[limit]["seen"] > j["done"]:
                raise ValueError("TBZG PI before full group")
        elif policy in (1, 2) and j["seen"] < jobs[limit]["post"]:
            raise ValueError("TBZS group publication")
        if policy == 3 and k%4 and not seen <= j["start"] < done:
            raise ValueError("TBZS single-credit publication")
        for field in ("pre", "after"):
            raw = j[field]
            current = (raw >> 16) & 63
            if ((raw & ~0x0f3f8000) != ECHO | tail or not max(head, k+1) <= current <= tail
                    or (policy == 1 and current != tail)):
                raise ValueError("TBZS unready or regressing HEAD")
            head = current
        service = sum(j[f] for f in PI)
        ready = jobs[limit]["seen"] if gap is not None else j["seen"]
        if max(done, ready, jobs[tail-1]["post"]) + service > j["done"]:
            raise ValueError("TBZS PI service outside consumer bracket")
        elapsed += j["post"] - j["start"] + service
        seen, post, done = j["seen"], j["post"], j["done"]
    if elapsed > a["wall"]:
        raise ValueError("TBZS disjoint intervals exceed wall")


def validate(lines, *, physical=True, profile="sizes"):
    sizes = {"bands": (37, 56, 37, 56), "gap": (1, 1, 1, 1), "sizes": (1, 2, 37, 56)}[profile]
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    if not physical and rows == [NO_CART]:
        return dict(physical=False, terminal=NO_CART)
    if (not physical or len(rows) != 278 or rows[-1] != END
            or rows[:2] != ["TBZS,READY,aux=54425a53", "TBZS,START,aux=54425a53"]):
        raise ValueError("TBZS incomplete capture")
    media = _row(rows[2], "MEDIA,build=tbzs29", "lba sectors hz flags c1 init after")
    # Config values are decimal on the media line, unlike the JOB status after PI.
    if (media["lba"] != 15668224 or media["sectors"] != 2048 or media["hz"] != 46875000
            or media["flags"] & 7 != 7 or media["c1"] != media["after"]):
        raise ValueError("TBZS media mapping")
    arms = []
    for i in range(16):
        base = 3 + i*17
        a = _row(rows[base], "ARM", "i n policy echo last off diff wait wall settle total")
        policy = 1 if profile == "gap" else (i + i//4) % 4
        if (a["i"], a["n"], a["policy"]) != (i, sizes[i//4], policy):
            raise ValueError("TBZS wrong size or policy")
        _arm(a, 16)
        a["jobs"] = [_row(line, "JOB",
            "i k start post low seen pre after cache arm pi ack restore done")
            for line in rows[base+1:base+17]]
        gap = None
        if profile == "gap":
            gap = (16384,8192,4096,2048,1024,512,256,0)[i//2]
            a["gap"] = gap
        _check_jobs(a, gap)
        arms.append(a)
    ref = _row(rows[-3], "REF", "n jobs echo last off diff wait pi wall settle total")
    _arm(ref, 32)
    if ref["n"] != 64 or ref["jobs"] != 32 or not 0 < ref["pi"] <= ref["wall"] - ref["wait"]:
        raise ValueError("TBZS reference")
    state = _row(rows[-2], "STATE", "calls stages arms restores sectors boot guards aux error")
    if state != dict(calls=304, stages=304, arms=304, restores=304, sectors=4096 + 64*sum(sizes),
                     boot=0x03071240, guards=1, aux=1, error=0):
        raise ValueError("TBZS handback")
    return dict(physical=True, media=media, arms=arms, reference=ref, state=state, terminal=END)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
