"""Offline N1 display and eligible-slot comparison. No device operations.

verify(arm, guest_bytes) checks one complete boot. compare(left, right) aligns
two verified results by position. All signed differences are right minus left.
"""
import re
import subprocess


# Experiment 9, run fab8f9f3b28e43438c020423ea2c325c, physical-placement-20261225/2-P.
# awk '$1=="T"{print $4" "$5}' guest_usb.log | zhash -
ORACLE_ZHASH = "f893b22e49b1950c1b87e8f56b8223c7647303a5756397b2ff8e5c50968a8852"
ARMS = ("P062", "P060", "W062", "W060")
STRIDE = 41_312
KV_BYTES = 0x120000
COUNT_PER_MS = 46_875
POSITIONS = range(6, 64)
COUNTERS = ("token_ticks", "cart_bytes", "dma_ticks", "busy_ticks", "bursts")
PROFILE = "pi sd gemv idle pair load w8 attn choose".split()
ADDRESSES = "res state kv area slot0 pb kept0 keptlast".split()
P_FIELDS = " ".join(k + r"=(\d+\.\d)" for k in PROFILE) + r" read=(\d+\.\d\d)MB rest=(\d+\.\d)"
B_FIELDS = " ".join(k + r"=(\d+)" for k in COUNTERS)


def _check_oracle(tokens):
    payload = "".join(f"{token} {crc}\n" for token, crc in tokens).encode("ascii")
    try:
        digest = subprocess.run(["zhash", "-"], input=payload, capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("zhash failed while checking the token oracle") from exc
    if digest.stdout.split()[:1] != [ORACLE_ZHASH.encode("ascii")]:
        raise ValueError("64 token IDs or logit CRCs differ from the original 2-P oracle")


def verify(arm: str, text: bytes) -> dict:
    """Raise ValueError for incomplete, out-of-order or inconsistent captures."""
    if arm not in ARMS:
        raise ValueError(f"unknown N1 display arm {arm!r}")
    width, eligible = (320 if arm[0] == "P" else 640), int(arm[1:])
    rows = text.decode("ascii").splitlines()
    if any("ERR" in row for row in rows):
        raise ValueError("guest ERR marker")
    # First six tokens carry per-layer debug traces. No timing is inferred from them.
    lines = iter(row for row in rows if row and
                 not row.startswith(("[Debug]: Started", "PAD,", "WARNING:", "V ")))

    def take(pattern):
        line = next(lines, "")
        match = re.fullmatch(pattern, line, re.ASCII)
        if not match:
            raise ValueError(f"expected {pattern[:48]}, got {line[:80]!r}")
        return match.groups()

    (origin,) = take(rf"VI,control=12802,width={width},origin=(\d+),rows=0")
    vi = dict(control=12802, width=width, origin=int(origin), rows=0)
    take("SDL,list=1")
    (free,) = take(r"KEPT,26,slots=62,bytes=3236352,free=(\d+)")
    kept = dict(blocks=26, slots=62, bytes=3_236_352, free=int(free))
    csize, breaks = take(r"SD,csize=(\d+),breaks=(\d+),mem=8388608")
    sd = dict(csize=int(csize), breaks=int(breaks), mem=8_388_608)
    fields = ",".join(k + "=([0-9a-f]{8})" for k in ADDRESSES)
    place = dict(zip(ADDRESSES, (int(x, 16) for x in take(f"PLACE,arm={arm[0]}," + fields))))
    hi = place["kv"] + KV_BYTES
    if not (0x80000000 <= place["kv"] < hi <= place["area"] == place["slot0"]
            and place["area"] + 62 * STRIDE <= place["kept0"] < place["keptlast"] < 0x80800000):
        raise ValueError("inconsistent KV, expert and kept allocation in PLACE")
    place["arm"] = arm[0]
    take(f"SLOTS,test=N1_DISPLAY_SLOTS,arm={arm},allocated=62,eligible={eligible},"
         f"stride={STRIDE},pi=40/0/15/0,extra_sd=0")
    slots = dict(allocated=62, eligible=eligible, stride=STRIDE, pi="40/0/15/0", extra_sd=0)
    slot_map = []
    for pos in range(0, 64, 16):
        # Unused KV tail is borrowed from high addresses down. hi is exclusive.
        borrowed = (KV_BYTES - 16 - (pos // 16 + 1) * 0x24000) // STRIDE
        active, first, lo = eligible + borrowed, hi - STRIDE, hi - borrowed * STRIDE
        take(f"SLOT_MAP,pos={pos},active={active},borrowed={borrowed},"
             f"first={first:08x},lo={lo:08x},hi={hi:08x}")
        slot_map.append(dict(pos=pos, active=active, borrowed=borrowed, first=first, lo=lo, hi=hi))
    take("XINIT,mode=1,pool=2048,read_errors=0,list=1")

    tokens, samples = [], []
    for pos in range(64):
        token, crc, printed = take(rf"T 0 {pos} (\d+) ([0-9a-f]{{8}}) (\d+\.\d)")
        tokens.append((token, crc))
        if pos not in POSITIONS:
            continue
        profile = dict(zip(PROFILE + ["read_mb", "rest"], map(float, take(f"P {pos} " + P_FIELDS))))
        counters = dict(zip(COUNTERS, map(int, take(f"B {pos} " + B_FIELDS))))
        ms = counters["token_ticks"] / COUNT_PER_MS
        if ms <= 0 or abs(ms - float(printed)) > 0.05001:
            raise ValueError(f"T/B timing mismatch at position {pos}")
        if abs(counters["cart_bytes"] / 1e6 - profile["read_mb"]) > 0.00501:
            raise ValueError(f"P/B byte mismatch at position {pos}")
        samples.append(dict(pos=pos, id=int(token), crc=crc, ms=ms, profile=profile, **counters))

    (reported,) = take(r"S,err=none,steps=58,mean_ms=(\d+\.\d\d)")
    take("XS,tokens=0,sectors=0,bad=0,fail=0")
    take("STATUS,N1_DISPLAY_SLOTS,passed")
    take("SAVE_DMA_COMPLETE,DONE")
    if next(lines, None) is not None:
        raise ValueError("unexpected records after terminal")
    mean = sum(s["token_ticks"] for s in samples) / (len(samples) * COUNT_PER_MS)
    if abs(float(reported) - mean) > 0.0055:  # guest accumulates binary32 and prints two decimals
        raise ValueError("S mean disagrees with B token ticks")
    _check_oracle(tokens)
    return dict(arm=arm, oracle_zhash=ORACLE_ZHASH, tokens=len(tokens), steps=len(samples),
                mean_ms=mean, vi=vi, kept=kept, sd=sd, place=place, slots=slots,
                slot_map=slot_map, samples=samples)


def compare(left: dict, right: dict) -> dict:
    """Paired count and allocation deltas. Counters can overlap, so never add them."""
    for boot in (left, right):
        if (boot["oracle_zhash"] != ORACLE_ZHASH or
                [r["pos"] for r in boot["samples"]] != list(POSITIONS)):
            raise ValueError("unaligned or unverified N1 samples")
    deltas = []
    for a, b in zip(left["samples"], right["samples"]):
        if (a["id"], a["crc"]) != (b["id"], b["crc"]):
            raise ValueError(f"token mismatch at position {a['pos']}")
        diff = {k: b[k] - a[k] for k in COUNTERS}
        deltas.append(dict(pos=a["pos"], ms=diff["token_ticks"] / COUNT_PER_MS, **diff))
    allocation = {key: right["place"][key] - left["place"][key] for key in ADDRESSES}
    active = [b["active"] - a["active"] for a, b in zip(left["slot_map"], right["slot_map"])]
    return dict(left=left["arm"], right=right["arm"], steps=len(deltas),
                delta_mean_ms=sum(r["token_ticks"] for r in deltas) / (len(deltas) * COUNT_PER_MS),
                delta_cart_bytes=sum(r["cart_bytes"] for r in deltas),
                delta_allocated=right["slots"]["allocated"] - left["slots"]["allocated"],
                delta_eligible=right["slots"]["eligible"] - left["slots"]["eligible"],
                delta_free=right["kept"]["free"] - left["kept"]["free"],
                delta_place=allocation, delta_active=active, deltas=deltas)
