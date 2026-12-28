"""Check the V6QL grouped QKV handoff through the last ordered O consumer."""
from collections import deque
from functools import partial

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from sc64_trace import MASK
from v6_k3_stripe_log import PROFILE, _read
from v6_qkv_owned_log import PRE, claim, preload
from v6_qkv_train_log import LANDING, diagnostics


END = "V6QL,END,mode=image_c,cases=10,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
BOOT = dict(build="v6ql28", memory=8388608, schema=1, cases=10)
PLAN = dict(arms="frrfrffrfr", diag_first=8, layer=3, live=34, qkv_lens=24, qkv_bytes=611328,
            o_lens=13, o_bytes=312576)
SETUP = "id act_lo act_hi const_lo const_hi phase_lo phase_hi"
CASE = ("id arm diag start qkv_end end qkv_lens qkv_bytes o_lens o_bytes "
        "qk_mask v_mask o_mask weight_lines o_lines")
PHASE = "id rope append attention attention_end prep prep_end o"
CHECK = "id raw_bad qkv_bad kv_bad attn_bad o_bad bytes_bad guard_bad dmem_bad ok"
read = partial(_read, prefix="V6QL")


def output_cuts():
    """Aligned layer 3 minus 0x01ba0000. O0 already joins on the QKV train."""
    seq = 24
    for b in range(1, 12):
        src = 0x10142000 + 28416*b if b < 4 else 0x10790900 + 28416*(b-4)
        first = min(28416, 0x20000-src%0x20000)
        parts = [(0, first)]
        if first < 28416:
            parts.append((first, 28416-first))
            parts.sort(key=lambda p: -p[1])
        for j, (off, size) in enumerate(parts):
            yield dict(seq=seq, band=20+b, off=off, src=src+off, dst=LANDING[b%4]+off,
                       bytes=size, wr=size-1, ready=int(j+1 == len(parts)))
            seq += 1


def output_timeline(c, phase, pieces, work):
    """Check the four slots and all legal PI progress windows on the CPU."""
    def at(t):
        return (t-c["qkv_end"]) & MASK

    start = at(phase["o"])
    windows = [(at(phase[a]), at(phase[b])) for a, b in
               (("append", "attention"), ("attention_end", "prep"), ("prep_end", "o"))]
    spans = []
    for b, r in enumerate(work):
        lo, hi = at(r["lo"]), at(r["hi"])
        if (r["id"], r["band"]) != (c["id"], b) or not start < lo < hi < c["after_qkv"]:
            raise ValueError(f"wrong V6QL O order at {c['id']}/{b}")
        spans.append((lo, hi))
        windows.append((start, lo))
        start = hi

    # A launch follows the prior clear as soon as its slot is free. The
    # first three slots were released by V1..3 at the QKV handoff.
    previous = 0
    polls = [0]*len(windows)
    for p in pieces:
        b = p["band"]-20
        opened, length, join, idle, clear = (at(p[k]) for k in ("open", "len", "join", "idle", "clear"))
        released = max(previous, spans[b-4][1] if b >= 4 else 0)
        if not released < opened < length < join < idle < clear < spans[b][0]:
            raise ValueError(f"wrong V6QL landing or join at {c['id']}/{p['seq']}")
        limit = at(phase["rope"]) if not previous else next(
            (hi for lo, hi in windows if lo <= released < hi), 0)
        if length >= limit:
            raise ValueError("V6QL skipped output launch or issue inside reader")
        slot = next((j for j, (lo, hi) in enumerate(windows) if lo < join < clear < hi), None)
        if slot is None:
            raise ValueError("V6QL PI poll inside measured reader")
        # Progress before the matching O read can wait for its own pieces.
        # Earlier checkpoints never spin. A busy early probe emits no join.
        if slot < 3+b:
            polls[slot] += 1
            if p["status"] & 3 or polls[slot] > (1 if slot <= 3 else 2):
                raise ValueError("V6QL invalid nonblocking poll")
        previous = clear


def sample(rows, i, arm, previous, window):
    full = arm == "f"
    pre = read(rows, "PRE", PRE)
    setup = read(rows, "SETUP", SETUP)
    c = read(rows, "CASE", CASE)
    phase = read(rows, "PHASE", PHASE)
    expected = dict(id=i, arm=arm, diag=int(i >= PLAN["diag_first"]), qkv_lens=24, qkv_bytes=611328,
                    o_lens=13, o_bytes=312576, qk_mask=65535, v_mask=15, o_mask=4095,
                    weight_lines=10560 if full else 0, o_lines=528 if full else 96)
    if not expected.items() <= c.items() or setup["id"] != i or phase["id"] != i:
        raise ValueError(f"wrong V6QL case or ownership at {i}")
    # The print order differs from execution. First prepare X, build
    # rotary phases, then submit the constants before V0 maintenance.
    stamps = [previous, setup["act_lo"], setup["act_hi"], setup["phase_lo"],
              setup["phase_hi"], setup["const_lo"], setup["const_hi"], pre["v_lo"]]
    offsets = [(t-previous) & MASK for t in stamps]
    if offsets[-1] >= 2**31 or any(a >= b for a, b in zip(offsets, offsets[1:])):
        raise ValueError(f"wrong V6QL setup order at {i}")
    pre = preload(pre, i, full, setup["const_hi"], c["start"], "V6QL")
    for key in ("act", "const", "phase"):
        setup[key] = (setup[key+"_hi"]-setup[key+"_lo"]) & MASK
    # PHASE starts and ends are Count stamps. In particular append to
    # attention includes a PI checkpoint. Do not report pure append cost.
    clocks = [c["start"], c["qkv_end"], *list(phase.values())[1:], c["end"]]
    offsets = [(t-c["start"]) & MASK for t in clocks]
    if not offsets[-1] < window < 2**31 or any(a >= b for a, b in zip(offsets, offsets[1:])):
        raise ValueError(f"wrong V6QL phase or profile at {i}")
    c.update(total=offsets[-1], qkv=offsets[1], after_qkv=offsets[-1]-offsets[1])
    pi, qk, v = diagnostics(rows, "V6QL", dict(c, end=c["qkv_end"]), "t", after=output_cuts())
    o = []
    if c["diag"]:
        o = [read(rows, "O", "id band lo hi") for _ in range(12)]
        output_timeline(c, phase, pi[24:], o)
    check = read(rows, "CHECK", CHECK)
    if check != dict(id=i, raw_bad=0, qkv_bad=0, kv_bad=0, attn_bad=0, o_bad=0, bytes_bad=0,
                     guard_bad=0, dmem_bad=0, ok=1):
        raise ValueError(f"V6QL arithmetic, transport, or guard failure at {i}")
    return dict(c, pre=pre, setup=setup, phase=phase, pi=pi, qk=qk, v=v, o=o, check=check)


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "V6QL")
    boot = read(rows, "BOOT", " ".join(BOOT))
    plan = read(rows, "PLAN", " ".join(PLAN))
    if boot != BOOT or plan != PLAN:
        raise ValueError("wrong V6QL build or plan")
    lease = claim(rows, "V6QL")
    preflight = read(rows, "PREFLIGHT", "raw_words raw_bad guard_bad ok")
    if preflight != dict(raw_words=384, raw_bad=0, guard_bad=0, ok=1):
        raise ValueError("V6QL Q0 preflight failed")
    cases, profiles = [], []
    for i, arm in enumerate(plan["arms"]):
        p = read(rows, "PROFILE", PROFILE)
        check_profile(dict(p, **{"pass": p["id"]}), image, i)
        previous = cases[-1]["end"] if cases else lease["scratch_end"]
        cases.append(sample(rows, i, arm, previous, p["window"]))
        profiles.append(p)
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra V6QL records")
    return dict(image=image, mode=mode, boot=boot, plan=plan, lease=lease, preflight=preflight,
                profiles=profiles, cases=cases, measured_ids=list(range(8)), diagnostic_ids=[8, 9],
                terminal=terminal, timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.240
