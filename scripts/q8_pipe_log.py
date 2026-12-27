"""Verify and account for two-slot ROM-to-RSP pipeline receipts."""
from collections import deque
from math import ceil
from statistics import mean

import verify_q8_band
from sc64_trace import MASK, fields, uint

ORDER = ("serial", "overlap", "overlap", "serial")
DENSE = ("file_order", "larger_first", "larger_first", "file_order")
CHECKPOINT = ("larger_first", "checkpoint", "checkpoint", "larger_first")
PIPELINED = ("serial", "tile", "retimed", "retimed", "tile", "serial")
FULL_ORDER = ("serial", "retimed", "retimed", "serial")
RESIDENT_ORDER = ("retimed", "resident", "adjusted", "adjusted", "resident", "retimed")
FULL_RESIDENT_ORDER = ("retimed", "adjusted", "adjusted", "retimed")
PACKET_ORDER = ("a", "b", "c", "c", "b", "a")
RETRY_ORDER = ("c", "d", "e", "e", "d", "c")
PATH_ORDER = ("f", "c", "e", "e", "c", "f")
FIXED_ORDER = ("c", "d", "p", "p", "d", "c")
FIXED_PLAN = ("Q8PIPE,FIXED_PLAN,order=" + "/".join(FIXED_ORDER) +
              ",c=control,d=alternate_single,p=primary")
PATH_PLAN = ("Q8PIPE,PATH_PLAN,order=" + "/".join(PATH_ORDER) +
             ",f=fast_control,c=retry_control,e=fast_primary_retry")
RETRY_PLAN = ("Q8PIPE,RETRY_PLAN,order=" + "/".join(RETRY_ORDER) +
              ",c=control,d=alternate_single,e=primary_retry")
PACKET_PLAN = ("Q8PIPE,PACKET_PLAN,order=" + "/".join(PACKET_ORDER) +
               ",a=slices_adjusted,b=biased_adjusted,c=biased_retimed")
TILE_FIELDS = ",tiles=48,inputs=512/2048,output=256,dmem=0/512/2560,scratch=1"
RESIDENT_PLAN = "Q8PIPE,RESIDENT_PLAN,preload=1536,inputs=2048,output=256,dmem=0/1536/3584,pc=0/8/16"
FULL_BANDS = 250
N = 8
PERIOD = 64  # 51 units of 2 KiB per band, 64 per cartridge page.
# Frozen incoming-band checkpoints from the independent .210 timing model.
RETIMED = (
    0, 33, 23, 35, 0, 44, 32, 24, 36, 0, 44, 32, 25, 36, 0, 42,
    31, 25, 37, 0, 42, 30, 27, 38, 0, 41, 29, 28, 38, 0, 39, 28,
    28, 40, 0, 39, 27, 29, 38, 0, 38, 26, 30, 41, 0, 37, 26, 31,
    43, 0, 36, 25, 32, 44, 0, 36, 24, 32, 44, 0, 35, 23, 33, 0,
)
# .272 incoming-band schedule for the shorter resident-input loop.
ADJUSTED = (
    0, 35, 25, 37, 0, 47, 34, 26, 39, 0, 47, 34, 27, 39, 0, 45,
    33, 27, 40, 0, 45, 32, 29, 41, 0, 44, 31, 30, 41, 0, 42, 30,
    30, 43, 0, 42, 29, 31, 41, 0, 41, 28, 32, 44, 0, 40, 28, 33,
    46, 0, 39, 27, 34, 47, 0, 39, 26, 34, 47, 0, 38, 25, 35, 0,
)
# Frozen before the full packet run. A probe at 48 follows the final tile
# reduction of the previous band, before its winning row is published.
PACKET_TILES = (
    0, 39, 28, 42, 0, 48, 38, 29, 44, 0, 48, 38, 30, 44, 0, 47,
    37, 30, 45, 0, 46, 36, 33, 46, 0, 45, 35, 34, 46, 0, 47, 34,
    34, 48, 0, 47, 33, 35, 46, 0, 46, 31, 36, 46, 0, 45, 31, 37,
    47, 0, 44, 30, 38, 48, 0, 44, 29, 38, 48, 0, 43, 28, 39, 0,
)
# Calibrated on the first ABC half of the full packet capture. Entries
# refer to the incoming band, sampled after a tile of the preceding band.
PACKET_SINGLE = (
    0, 40, 29, 40, 0, 1, 39, 30, 41, 0, 1, 39, 31, 42, 0, 47,
    35, 32, 43, 0, 47, 36, 33, 44, 0, 47, 35, 35, 44, 0, 46, 35,
    34, 45, 0, 45, 33, 36, 46, 0, 44, 32, 37, 47, 0, 43, 32, 38,
    48, 0, 42, 32, 37, 1, 0, 41, 30, 39, 1, 0, 40, 29, 40, 0,
)
PACKET_EARLY = (
    0, 39, 28, 39, 0, 1, 38, 29, 40, 0, 1, 38, 30, 40, 0, 47,
    37, 31, 42, 0, 47, 35, 33, 43, 0, 46, 34, 33, 43, 0, 45, 33,
    34, 45, 0, 44, 32, 35, 46, 0, 43, 31, 35, 46, 0, 42, 31, 36,
    48, 0, 42, 30, 38, 1, 0, 40, 29, 38, 1, 0, 39, 28, 39, 0,
)
PACKET_RETRY = (
    0, 40, 29, 40, 0, 0, 39, 30, 41, 0, 0, 39, 31, 41, 0, 0,
    38, 32, 43, 0, 48, 36, 34, 44, 0, 47, 35, 34, 44, 0, 46, 34,
    35, 46, 0, 45, 33, 36, 47, 0, 44, 32, 36, 47, 0, 43, 32, 37,
    0, 0, 43, 31, 39, 0, 0, 41, 30, 39, 0, 0, 40, 29, 40, 0,
)
STAGES = ("sp_in", "run_wait", "sp_out", "reduce")
POINTS = ("launch_lo", "len_lo", "launch_hi", "join_lo", "join_hi", "compute_lo", "compute_hi")
END = "Q8,END,pass=1,errors=0"


def _read(rows, tag, keys):
    raw = rows.popleft() if rows else []
    if raw[:2] != ["Q8PIPE", tag]:
        raise ValueError(f"expected Q8PIPE {tag}")
    data = fields(raw[2:])
    if set(data) != set(keys.split()):
        raise ValueError(f"invalid {tag} fields")
    return {k: v if k in ("mode", "result") else uint(v, 32) for k, v in data.items()}


def _duration(r):
    if not 0 < r["total"] < 2**31 or (r["end"]-r["start"]) & MASK != r["total"]:
        raise ValueError("invalid wall endpoints")


def _board(rows, dense):
    b = _read(rows, "BOARD", "cart_a cart_b bytes scale_offset slot_a slot_b lat pwd pgs rls")
    if (b["cart_a"], b["cart_b"], b["bytes"], b["scale_offset"]) != (
            0x10080000, 0x10099800 if dense else 0x100a0000, 104448, 98304):
        raise ValueError("wrong Q8 pipeline ROM layout")
    left, right = b["slot_a"], b["slot_b"]
    if (left % 2048 or right % 2048 or left < 16 or left+b["bytes"]+32 > right
            or right+b["bytes"]+16 > 8 << 20):
        raise ValueError("invalid Q8 RDRAM slots")
    if any(b[key] >= 1 << bits for key, bits in zip(("lat", "pwd", "pgs", "rls"), (8, 8, 4, 2))):
        raise ValueError("invalid domain 1 timing")
    return b


def _dense_band(rows, r, index, *, pipeline=False, lean=False):
    stages = "" if lean else "sp_in run_wait sp_out reduce "
    b = _read(rows, "BAND", f"pass band slot chunks first_part compute_lo compute_hi {stages}winner")
    prefix = min(104448, 131072 - (index * 104448) % 131072)
    pieces = [(0, 0, prefix)]
    if prefix < 104448:
        pieces.append((1, prefix, 104448-prefix))
    if pipeline or r["mode"] in CHECKPOINT:
        pieces.sort(key=lambda x: -x[2])
    if (b["pass"], b["band"], b["slot"], b["winner"], b["chunks"], b["first_part"]) != (
            r["pass"], index, index % 2, (15, 31)[index % 2], len(pieces), pieces[0][0]):
        raise ValueError("wrong packed band, slot, count or winner")
    if pipeline:
        stamps = "" if lean else "setup probe winner_count "
        stage = _read(rows, "TILE", f"pass band {stamps}launches reads early fill drain")
        early = 0 if r["mode"] == "serial" else 47
        if (stage["pass"], stage["band"], stage["launches"], stage["reads"],
                stage["early"], stage["fill"], stage["drain"]) != (r["pass"], index, 48, 48, early, 1, 1):
            raise ValueError("wrong scratch turnover, SP launches or band drain")
        b["tile"] = stage
    parts = []
    for order, (part, offset, size) in enumerate(pieces):
        x = _read(rows, "CHUNK", "pass band part order offset bytes launch_lo len_lo "
                  "launch_hi join_lo join_hi wait join_status")
        if (x["pass"], x["band"], x["part"], x["order"], x["offset"], x["bytes"]) != (
                r["pass"], index, part, order, offset, size):
            raise ValueError("fragment address, length or order does not match the page cut")
        for k in POINTS[:5]:
            x[k] = (x[k]-r["start"]) & MASK
        if not (x["launch_lo"] < x["len_lo"] < x["launch_hi"] <= x["join_lo"] < x["join_hi"]
                <= r["total"] and x["wait"] == x["join_hi"]-x["join_lo"] and
                not x["join_status"] & 4 and (not parts or parts[-1]["join_hi"] <= x["launch_lo"])):
            raise ValueError("invalid or overlapping PI fragment intervals")
        x["launch"] = x["launch_hi"] - x["launch_lo"]
        parts.append(x)
    for k in ("compute_lo", "compute_hi"):
        b[k] = (b[k]-r["start"]) & MASK
    for k in ("launch_lo", "launch_hi", "join_lo", "join_status"):
        b[k] = parts[0][k]
    b["join_hi"] = parts[-1]["join_hi"]
    if not b["join_hi"] <= b["compute_lo"] < b["compute_hi"] <= r["total"]:
        raise ValueError("consumer before final fragment")
    b.update(parts=parts, wait=sum(p["wait"] for p in parts),
             launch=sum(p["launch"] for p in parts))
    if lean:
        b["compute"] = b["compute_hi"] - b["compute_lo"]
        return b
    return _compute(b)


def _band(rows, r, index):
    b = _read(rows, "BAND", "pass band slot launch_lo len_lo launch_hi compute_lo compute_hi "
              "join_lo join_hi wait join_status sp_in run_wait sp_out reduce winner")
    if ((b["pass"], b["band"], b["slot"], b["winner"]) !=
            (r["pass"], index, index % 2, (15, 31)[index % 2]) or b["join_status"] & 4):
        raise ValueError("wrong band, slot, winner or PI error")
    # Modulo gives the order on one short wall interval even across Count wrap.
    for k in POINTS:
        b[k] = (b[k] - r["start"]) & MASK
    if not (b["launch_lo"] < b["len_lo"] < b["launch_hi"] <= b["join_lo"] < b["join_hi"]
            <= b["compute_lo"] < b["compute_hi"] <= r["total"]):
        raise ValueError("invalid launch/join/compute interval")
    if b["wait"] != b["join_hi"] - b["join_lo"]:
        raise ValueError("join interval disagrees with wait")
    b["launch"] = b["launch_hi"] - b["launch_lo"]
    return _compute(b)


def _compute(b):
    b["compute"] = b["compute_hi"] - b["compute_lo"]
    b["setup_and_winner"] = b["compute"] - sum(b[k] for k in STAGES)
    if b["setup_and_winner"] <= 0 or any(b[k] == 0 for k in STAGES):
        raise ValueError("invalid compute stages")
    return b


def _tiles(n):
    # Frozen .77 rule, recomputed independently of the guest's lookup table.
    for band in range(1, n):
        prefix = 131072 - band * 104448 % 131072
        if prefix < 104448:
            first = max(prefix, 104448-prefix)
            service = ceil((first/49.33 + 1.612) * 46.875)
            yield band, ceil((service + 2500) * 48 / (127343 + 2/3))


def _probes(rows, r, n):
    def sample(tag, band, tile):
        p = _read(rows, tag, "pass band tile lo hi status result")
        if ((p["pass"], p["band"], p["tile"]) != (r["pass"], band, tile)
                or p["status"] & 4 or p["result"] != ("busy" if p["status"] & 3 else "hit")):
            raise ValueError("invalid checkpoint position or PI status")
        for key in ("lo", "hi"):
            p[key] = (p[key] - r["start"]) & MASK
        return p

    probes = {}
    for band, tile in _tiles(n):
        if r["mode"] in ("retimed", "resident"):
            tile = RETIMED[band % PERIOD]
        elif r["mode"] in ("adjusted", "a", "b"):
            tile = ADJUSTED[band % PERIOD]
        elif r["mode"] in ("c", "f"):
            tile = PACKET_TILES[band % PERIOD]
        elif r["mode"] == "d":
            tile = PACKET_SINGLE[band % PERIOD]
        elif r["mode"] in ("e", "p"):
            tile = PACKET_EARLY[band % PERIOD]
        p = sample("PROBE", band, tile)
        retry = PACKET_RETRY[band % PERIOD] if r["mode"] == "e" else 0
        if retry and p["result"] == "busy":
            first = p
            p = sample("RETRY", band, retry)
            if not tile < retry <= 48 or first["hi"] >= p["lo"]:
                raise ValueError("retry must follow a completed busy check")
            # The last observation governs the single ACK and suffix
            # launch. Preserve the earlier read, never charge the tile
            # between these separate brackets as probe time.
            p["initial"] = first
        probes[band] = p
    return probes


def _probe_costs(probes, bands):
    # The probe is charged to the previous band's compute bracket. On hit
    # it also includes the first ACK and second launch, counted in CHUNK.
    hits = occupied = nested_wait = nested_launch = hidden = 0
    for band, p in probes.items():
        prior = bands[band-1]
        first, second = bands[band]["parts"]
        if not prior["compute_lo"] <= p["lo"] < p["hi"] <= prior["compute_hi"]:
            raise ValueError("checkpoint outside the producing compute interval")
        duration = p["hi"] - p["lo"]
        if "initial" in p:
            first_check = p["initial"]
            if not prior["compute_lo"] <= first_check["lo"] < first_check["hi"] < p["lo"]:
                raise ValueError("first busy check outside producing compute")
            duration += first_check["hi"] - first_check["lo"]
        if duration >= prior.get("setup_and_winner", prior["compute"]):
            raise ValueError("checkpoint overlaps recorded reducer stages")
        if "setup_and_winner" in prior:
            prior["setup_and_winner"] -= duration
        occupied += duration
        if p["result"] == "hit":
            if (first["join_status"] != p["status"] or first["join_lo"] < p["lo"]
                    or second["launch_hi"] > p["hi"] or second["join_lo"] < prior["compute_hi"]):
                raise ValueError("checkpoint hit requires nested ACK and suffix launch only")
            hits += 1
            nested_wait += first["wait"]
            nested_launch += second["launch"]
            hidden += prior["compute_hi"] - second["launch_lo"]
    return dict(hits=hits, misses=len(probes)-hits, probe_count=occupied,
                nested_wait=nested_wait, nested_launch=nested_launch,
                probe_control=occupied-nested_wait-nested_launch, nested_fragment=hidden)


def _merge(rows, case):
    # The VI read and return to the caller separate the sweep and merge.
    g = _read(rows, "GLOBAL", "pass lo hi total winner value_bits")
    gap = (g["lo"] - case["end"]) & MASK
    if (g["pass"] != case["pass"] or not g["total"] or
            (g["hi"] - g["lo"]) & MASK != g["total"] or
            case["total"] + gap + g["total"] >= 1 << 31):
        raise ValueError("invalid global winner or merge bracket")
    return dict(g, gap=gap)


def _resident_setup(rows, case):
    """The IMEM and input brackets precede mode 6 and the first PI launch."""
    kernel = _read(rows, "KERNEL", "pass mode lo hi total")
    act = _read(rows, "ACT", "pass mode lo hi total writeback preload")
    for row in (kernel, act):
        if ((row["pass"], row["mode"]) != (case["pass"], case["mode"]) or
                row["total"] != (row["hi"]-row["lo"]) & MASK):
            raise ValueError("incorrect dense setup identity or duration")
    # Use the first PI launch as origin even when CP0 Count wraps in setup.
    k0, k1, a0, a1 = [(case["start"]-row[key]) & MASK
                      for row in (kernel, act) for key in ("lo", "hi")]
    preload = 0 if case["mode"] == "retimed" else 1536
    if (not 2**31 > k0 >= k1 >= a0 >= a1 > 0 or
            (act["writeback"], act["preload"]) != (1536, preload)):
        raise ValueError("invalid kernel order or DMEM activation preload")
    case.update(kernel=kernel, activation=act)
    # Keep the variable profile/VI alignment gap separate from performed work.
    return dict(kernel_count=kernel["total"], activation_count=act["total"],
                setup_gap=k1-a0+a1, with_activation=case["total"]+act["total"],
                with_kernel_and_activation=case["total"]+kernel["total"]+act["total"],
                through_setup_and_case=k0+case["total"])


def _case(rows, number, mode, checkpoint=False, n=N, pipeline=False, lean=False, resident=False):
    r = _read(rows, "CASE", "pass mode start end total vi_in vi_out pi_status sp_status ok")
    _duration(r)
    if ((r["pass"], r["mode"], r["ok"]) != (number, mode, 1) or r["pi_status"] & 7 or
            r["sp_status"] & 0x4f != 3 or max(r["vi_in"], r["vi_out"]) >= 1024):
        raise ValueError("wrong Q8 pipeline case, order or terminal state")
    setup = _resident_setup(rows, r) if resident else {}
    if n == FULL_BANDS:
        r["global"] = _merge(rows, r)
    probes = _probes(rows, r, n) if mode == "checkpoint" or pipeline else {}
    if mode in DENSE or checkpoint:
        bands = [_dense_band(rows, r, i, pipeline=pipeline, lean=lean) for i in range(n)]
    else:
        bands = [_band(rows, r, i) for i in range(n)]
    if bands[0]["launch_lo"] != 0:
        raise ValueError("initial PI launch must start the wall")
    for prior, now in zip(bands, bands[1:]):
        if mode == "serial" and not pipeline:
            valid = prior["compute_hi"] <= now["launch_lo"]
        else:
            early = probes.get(now["band"], {}).get("result") == "hit"
            valid = (prior["join_hi"] <= now["launch_lo"] and now["launch_hi"] <= prior["compute_lo"]
                     and (early or prior["compute_hi"] <= now["join_lo"]))
        if not valid:
            raise ValueError("invalid two-slot execution order")
    if _read(rows, "CHECK", "pass mode bytes logit_bits") != {
            "pass": number, "mode": mode, "bytes": 0, "logit_bits": 0}:
        raise ValueError("payload, guards, logit bits or winner mismatch")
    # Subtract nested CPU work once. PI service can overlap computation.
    parts = {k: sum(b[k] for b in bands) for k in ("launch", "wait", "compute")}
    parts["other"] = r["total"] - sum(parts.values())
    if n == FULL_BANDS:
        result = _read(rows, "GLOBAL_CHECK", "pass ties ok")
        g = r["global"]
        # The host scalar reference has the same maximum at row 15 of
        # each A band. The stable merge must select the first occurrence.
        if (result != {"pass": number, "ties": n//2, "ok": 1} or
                g["winner"] != bands[0]["winner"] or g["value_bits"] != 0x42c975fc):
            raise ValueError("global scalar check or earliest maximum mismatch")
        g["ties"] = result["ties"]
        parts.update(merge=g["total"], merge_gap=g["gap"],
                     through_merge=r["total"] + g["gap"] + g["total"])
        if resident:
            elapsed = setup["through_setup_and_case"] + g["gap"] + g["total"]
            if elapsed >= 1 << 31 or ((g["hi"] - r["kernel"]["lo"]) & MASK) != elapsed:
                raise ValueError("invalid elapsed interval from IMEM selection to merge")
            parts["kernel_to_merge"] = elapsed
    if checkpoint:
        r["probes"] = list(probes.values())
        parts.update(_probe_costs(probes, bands))
        if mode in RETRY_ORDER or mode in ("f", "p"):
            repeated = [p for p in probes.values() if "initial" in p]
            parts.update(retries=len(repeated),
                         retry_hits=sum(p["result"] == "hit" for p in repeated),
                         retry_count=sum(p["hi"] - p["lo"] for p in repeated))
        parts["other"] += parts["nested_launch"] + parts["nested_wait"]
        parts["compute_without_probe"] = parts["compute"] - parts["probe_count"]
        if parts["other"] < 0:
            raise ValueError("overlapping pipeline intervals")
    if pipeline and not lean:
        for i, band in enumerate(bands):
            stage = band["tile"]
            p = probes.get(i+1)
            # A probe for band i+1 consumes time in i. The measured probe
            # already contains any early ACK and launch on a hit.
            if (stage["probe"] != (p["hi"]-p["lo"] if p else 0) or
                    not stage["setup"] or not stage["winner_count"] or
                    band["setup_and_winner"] != stage["setup"]+stage["winner_count"]):
                raise ValueError("tile stage partition does not close")
    if pipeline:
        stages = () if lean else ("setup", "winner_count")
        for k in (*stages, "launches", "reads", "early", "fill", "drain"):
            parts["tile_"+k] = sum(b["tile"][k] for b in bands)
    parts["first_fill"] = bands[0]["join_hi"]
    parts["drain"] = bands[-1]["compute"]
    parts["later_wait"] = parts["wait"] - bands[0]["wait"]
    parts["busy_later"] = sum(bool(b["join_status"] & 3) for b in bands[1:])
    if mode in DENSE or checkpoint:
        follow = [b["parts"][1] for b in bands if b["chunks"] == 2]
        parts.update(first_fragment_wait=sum(b["parts"][0]["wait"] for b in bands[1:]),
                     extra_bytes=sum(p["bytes"] for p in follow),
                     extra_wait=sum(p["wait"] for p in follow),
                     extra_launch=sum(p["launch"] for p in follow),
                     extra_occupied=sum(p["join_hi"]-p["launch_lo"] for p in follow))
        if checkpoint:
            parts["extra_exposed"] = parts["extra_occupied"] - parts["nested_fragment"]
            parts["busy_suffix"] = sum(bool(p["join_status"] & 3) for p in follow)
    if lean:
        # Both intervals are already included in the whole-band bracket on a hit.
        parts["pi_outside_compute"] = (parts["launch"] + parts["wait"] -
                                       parts["nested_launch"] - parts["nested_wait"])
    else:
        for k in (*STAGES, "setup_and_winner"):
            parts[k] = sum(b[k] for b in bands)
    parts.update(setup)
    return dict(**r, bands=bands, counts=parts)


def _conditional(serial, case):
    """Use the same fill index in both serial controls. Include ack in the proxy.

    This is a diagnostic given the measured schedule, not a fitted service law.
    Bound each LEN write by len_lo and launch_hi. A fill already complete at
    join can still cost a status check and ack, left in the residual.
    """
    waits = []
    for i, b in enumerate(case["bands"][1:], 1):
        lo, hi = (mean(c["bands"][i]["join_hi"] - c["bands"][i][point] for c in serial)
                  for point in ("launch_hi", "len_lo"))
        first = max(0, lo - (b["join_lo"] - b["len_lo"]))
        last = max(0, hi - (b["join_lo"] - b["launch_hi"]))
        waits.append(dict(band=i, serial_len_to_join_end=(lo, hi), observed=b["wait"],
                          expected=(first, last), residual=(b["wait"]-last, b["wait"]-first)))
    rest = case["total"] - case["counts"]["later_wait"]
    return dict(waits=waits, expected_wall=[rest+sum(w["expected"][i] for w in waits)
                                           for i in (0, 1)])


def _profile(rows, image, number):
    p = _read(rows, "PROFILE", "pass mode boot data restored fast_on fast_end fast_off ok")
    return check_profile(p, image, number)


def check_profile(p, image, number):
    if ((p["pass"], p["mode"], p["boot"], p["restored"], p["ok"]) !=
            (number, image["mode"], image["boot"], image["boot"], 1)):
        raise ValueError("PI profile or restoration mismatch")
    registers = [p[k] for k in ("fast_on", "fast_end", "fast_off")]
    if p["mode"] == "image_c":
        if p["data"] != 0x000f0028 or [v >> 16 for v in registers] != [0x5b06, 0x5b06, 0x5b00]:
            raise ValueError("expected armed, still active, then disarmed mode 6")
    elif p["data"] != p["boot"] or any(registers):
        raise ValueError("fallback must use boot PI without a fast arm")
    return p


def _split_results(cases):
    baseline, probes = cases[::3], cases[1:3]
    result = []
    for i, (band, tile) in enumerate(_tiles(PERIOD)):
        rows = [c["bands"][band]["parts"] for c in cases]
        observations = [c["probes"][i] for c in probes]
        result.append(dict(
            band=band, tile=tile, first_bytes=rows[0][0]["bytes"], second_bytes=rows[0][1]["bytes"],
            hits=sum(p["result"] == "hit" for p in observations),
            busy_after=sum(bool(r[1]["join_status"] & 3) for r in rows[1:3]),
            control_wait=mean(c["bands"][band]["parts"][1]["wait"] for c in baseline),
            probe_wait=mean(r[1]["wait"] for r in rows[1:3]),
            probe_after_len=[p["lo"] - r[0]["len_lo"] for p, r in zip(observations, rows[1:3])],
            probe_cost=[p["hi"]-p["lo"] for p in observations]))
    return result


def _tile_splits(cases):
    """Distinguish a missed probe from a hit whose suffix still waits."""
    result = []
    adjusted = any(c["mode"] == "adjusted" for c in cases)
    for i, (band, original) in enumerate(_tiles(len(cases[0]["bands"]))):
        first, second = cases[0]["bands"][band]["parts"]
        item = dict(band=band, first_bytes=first["bytes"], second_bytes=second["bytes"],
                    original_tile=original, retimed_tile=RETIMED[band % PERIOD])
        if adjusted:
            item["adjusted_tile"] = ADJUSTED[band % PERIOD]
        if cases[0]["mode"] == "a":
            item.update(adjusted_tile=ADJUSTED[band % PERIOD], packet_tile=PACKET_TILES[band % PERIOD])
        elif cases[0]["mode"] in ("c", "f"):
            item.update(packet_tile=PACKET_TILES[band % PERIOD], primary_tile=PACKET_EARLY[band % PERIOD],
                        retry_tile=0 if cases[2]["mode"] == "p" else PACKET_RETRY[band % PERIOD])
            if cases[0]["mode"] == "c":
                item["single_tile"] = PACKET_SINGLE[band % PERIOD]
        for case in cases:
            probe = case["probes"][i]
            a, b = case["bands"][band]["parts"]
            item.setdefault(case["mode"], []).append(dict(
                pass_index=case["pass"], hit=probe["result"] == "hit",
                elapsed_from_len=probe["lo"]-a["len_lo"],
                suffix_busy=bool(b["join_status"] & 3), suffix_wait=b["wait"]))
        result.append(item)
    return result


def _header(rows, *, tuned, dense, n, tile_plan=None, lean=False, packet=False):
    # The standalone packet ROM links only resident kernels. Its first
    # record is IMAGE. Other ROMs require the original Q8 smoke results.
    if not packet:
        verify_q8_band.checked_prefix(rows)
    image = _read(rows, "IMAGE", "mode boot tuned fast_raw trace_raw ok") if tuned else None
    prep = _read(rows, "PREP", "start end total")
    _duration(prep)
    board = _board(rows, dense)
    # The short two-band scope emits BOARD but has no full sweep layout.
    if dense and n is not None and _read(rows, "LAYOUT", "base stride bands page") != dict(
            base=0x10080000, stride=104448, bands=n, page=131072):
        raise ValueError("unexpected packed placement")
    if tile_plan and (not rows or rows.popleft() != tile_plan.split(",")):
        raise ValueError("unexpected one-scratch plan")
    if lean and (not rows or rows.popleft() != ["Q8PIPE", "TIMING", "scope=band", "stages=absent"]):
        raise ValueError("missing whole-band timing declaration")
    if image:
        boot = sum(board[k] << (8*i) for i, k in enumerate(("lat", "pwd", "pgs", "rls")))
        fast, trace = image["fast_raw"] >> 16, image["trace_raw"] >> 16
        supported = fast == 0x5b00 and trace == 0x0800
        if (image["mode"] != ("image_c" if supported else "fallback") or
                (image["boot"], image["tuned"], image["ok"]) != (boot, 0x000f0028, 1) or
                (fast >> 8 == 0x5b and (fast != 0x5b00 or trace & 0x8000))):
            raise ValueError("inconsistent idle image C signatures or PI timing")
    return image, prep, board


def verify(lines, *, tuned=False, dense=False, checkpoint=False, period=False, pipeline=False,
           lean=False, full=False, resident=False, projection=False, scatter=False, packet=False,
           retry=False, path=False, fixed=False):
    lean = lean or full or resident
    pipeline = pipeline or lean
    period = period or pipeline
    n = FULL_BANDS if full else PERIOD if period else N
    checkpoint = checkpoint or period
    dense = dense or checkpoint
    rows = deque(line.split(",") for line in lines)
    order = PIPELINED if pipeline else CHECKPOINT if checkpoint else DENSE if dense else ORDER
    packet_fixture = packet or retry or path or fixed
    if packet_fixture:
        if not (resident and full and tuned) or projection or scatter or sum((packet, retry, path, fixed)) != 1:
            raise ValueError("expected full resident packet comparison")
        order = FIXED_ORDER if fixed else PATH_ORDER if path else RETRY_ORDER if retry else PACKET_ORDER
    elif projection or scatter:
        if not (resident and full and tuned):
            raise ValueError("expected full adjusted projection passes")
        order = ("adjusted",) * (8 if scatter else 4)
    elif resident:
        order = FULL_RESIDENT_ORDER if full else RESIDENT_ORDER
    elif full:
        order = FULL_ORDER
    plan = "Q8PIPE,TILE_PLAN,order=" + "/".join(order) + TILE_FIELDS if pipeline else None
    image, prep, board = _header(rows, tuned=tuned, dense=dense, n=n, tile_plan=plan,
                                 lean=lean, packet=packet_fixture)
    if resident and (not rows or rows.popleft() != RESIDENT_PLAN.split(",")):
        raise ValueError("unexpected resident DMEM layout")
    if packet and (not rows or rows.popleft() != PACKET_PLAN.split(",")):
        raise ValueError("incorrect signed packet comparison")
    if retry and (not rows or rows.popleft() != RETRY_PLAN.split(",")):
        raise ValueError("incorrect retry comparison")
    if path and (not rows or rows.popleft() != PATH_PLAN.split(",")):
        raise ValueError("incorrect packet path comparison")
    if fixed and (not rows or rows.popleft() != FIXED_PLAN.split(",")):
        raise ValueError("incorrect fixed single-check comparison")
    cases = []
    for number, mode in enumerate(order):
        profile = _profile(rows, image, number) if image else None
        case = _case(rows, number, mode, checkpoint, n, pipeline, lean, resident)
        if profile:
            case["profile"] = profile
        cases.append(case)
    if _read(rows, "END", "pass errors") != {"pass": 1, "errors": 0} or list(rows) != [END.split(",")]:
        raise ValueError("missing or duplicate pipeline terminal")
    summary = {}
    for mode in dict.fromkeys(order):
        group = [c for c in cases if c["mode"] == mode]
        parts = {k: mean(c["counts"][k] for c in group) for k in group[0]["counts"]}
        if pipeline:
            suffixes = [(p["result"], c["bands"][p["band"]]["parts"][1])
                        for c in group for p in c["probes"]]
            parts.update(hit_busy=sum(bool(s["join_status"] & 3) for v, s in suffixes if v == "hit")/len(group),
                         hit_wait=sum(s["wait"] for v, s in suffixes if v == "hit")/len(group),
                         miss_wait=sum(s["wait"] for v, s in suffixes if v == "busy")/len(group))
        wall = mean(c["total"] for c in group)
        summary[mode] = dict(**parts, wall=wall, with_prep=wall + prep["total"])
        if resident:
            summary[mode]["with_prep_and_activation"] = parts["with_activation"] + prep["total"]
        if full:
            summary[mode]["with_prep_and_merge"] = parts["through_merge"] + prep["total"]
            if resident:
                # Vector preparation is shared. Add its measured cost once per projected head.
                cost = summary[mode]["with_prep_and_merge"] + parts["activation_count"]
                summary[mode]["with_prep_activation_and_merge"] = cost
                summary[mode]["with_prep_kernel_activation_and_merge"] = cost + parts["kernel_count"]
    if not dense:
        for c in cases[1:3]:
            c["conditional"] = _conditional((cases[0], cases[3]), c)
    baseline, alternative = summary[order[0]], summary[order[len(order)//2]]
    delta = {k: baseline[k] - alternative[k] for k in baseline}
    result = dict(mode="boot", vector_prep=prep, board=board, cases=cases, **summary, saved=delta)
    if lean:
        result.update(timing_scope="band", stages_measured=False)
    if full:
        result["splits"] = _tile_splits(cases)
        result["rows"] = n * 128
        if packet:
            result["packet_saved"] = {k: summary["a"][k] - summary["b"][k] for k in baseline}
            result["retiming_saved"] = {k: summary["b"][k] - summary["c"][k] for k in baseline}
        if retry:
            result["single_saved"] = {k: summary["c"][k] - summary["d"][k] for k in baseline}
            result["retry_saved"] = {k: summary["d"][k] - summary["e"][k] for k in baseline}
        if path:
            result["fast_saved"] = {k: summary["c"][k] - summary["f"][k] for k in baseline}
            result["total_saved"] = {k: summary["c"][k] - summary["e"][k] for k in baseline}
        if fixed:
            result["single_saved"] = {k: summary["c"][k] - summary["d"][k] for k in baseline}
            result["primary_saved"] = {k: summary["d"][k] - summary["p"][k] for k in baseline}
    elif pipeline:
        fixed = summary["resident" if resident else "tile"]
        result["fixed_saved"] = {k: baseline[k]-fixed[k] for k in baseline}
        result["retiming_saved"] = {k: fixed[k]-alternative[k] for k in baseline}
        result["splits"] = _tile_splits(cases)
    elif period:
        result["splits"] = _split_results(cases)
    if image:
        result.update(mode=image["mode"], image=image, timing_usable=image["mode"] == "image_c")
    return result
