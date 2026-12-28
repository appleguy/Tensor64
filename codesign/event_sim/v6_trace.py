"""Native v6 STEP stream. Step zero is prompt prefill plus first prediction."""
from collections import defaultdict
from dataclasses import dataclass
from statistics import mean


# VR4300 scalar normal-half inner-loop occupancy, excluding cache and interlocks.
HALF_QK_CYCLES = 24
HALF_AV_CYCLES = 22.5  # two adjacent positions per iteration


@dataclass(frozen=True)
class Prediction:
    input_id: int
    next_id: int
    layers: tuple
    # Only the direct Q8 reader has physical sector requests.
    chunks: tuple = ()
    outer: int = 0
    n_input: int = 1


def read_trace(stream):
    arms, metadata = {}, {}
    for line in stream:
        fields = line.rstrip().split("\t")
        if fields[0] != "STEP":
            if fields[0] not in ("CALIBRATION", "BYTES", "DOWN"):
                raise ValueError("unknown trace row")
            metadata[fields[0]] = fields[1:]
            continue
        _, name, bits, mode, index, token, pred, route, *io = fields
        seq = arms.setdefault((int(bits), mode), {}).setdefault(name, [])
        ids = tuple(map(int, route.split(",")))
        if int(index) != len(seq) or not ids or len(ids) % 48 or (seq and len(ids) != 48):
            raise ValueError("invalid step or routing length")
        if mode == "free" and seq and (seq[-1].next_id in (1, 7) or seq[-1].next_id != int(token)):
            raise ValueError("broken autoregressive sequence")
        groups = tuple(ids[i:i+4] for i in range(0, len(ids), 4))
        if any(len(set(g)) != 4 or min(g) < 0 or max(g) >= 24 for g in groups):
            raise ValueError("invalid top four")
        chunks, outer = (), 0
        if io:
            _, _, transferred, calls, hist = io
            chunks = tuple(map(int, hist.split(",")))
            outer = int(calls)
            if (len(chunks) != 16 or min(chunks) < 0 or sum(chunks) < outer or
                    512 * sum(k*n for k, n in enumerate(chunks, 1)) != int(transferred)):
                raise ValueError("bad BRAM histogram")
        seq.append(Prediction(int(token), int(pred), groups[-12:], chunks, outer, len(ids)//48))
    if not arms:
        raise ValueError("empty trace")
    return arms, metadata


def compare(control, arms, bits):
    """Count divergence on the same prefixes separately from free generation."""
    baseline, matched, free = arms[8, "free"], arms[bits, "matched"], arms[bits, "free"]
    if not control.keys() == baseline.keys() == matched.keys() == free.keys():
        raise ValueError("prompt mismatch")
    changes = defaultdict(int)
    exact, stops, details = [], [], {}
    for name, seq in control.items():
        for a, b, c in zip(seq, baseline[name], matched[name], strict=True):
            if (a.input_id != b.input_id or a.input_id != c.input_id or
                    a.layers != b.layers or a.next_id != b.next_id):
                raise ValueError("control or forced prefix mismatch")
            changes["predictions"] += 1
            changes["next_changed"] += a.next_id != c.next_id
            for orig, new in zip(a.layers, c.layers, strict=True):
                changes["routes"] += 1
                changes["order_changed"] += orig != new
                changes["set_changed"] += set(orig) != set(new)
        base = [p.next_id for p in seq]
        alt = [p.next_id for p in free[name]]
        if base == alt:
            exact.append(name)
        if alt[-1] in (1, 7):
            stops.append(name)
        prefix = next((i for i, (a, b) in enumerate(zip(base, alt)) if a != b),
                      min(len(base), len(alt)))
        details[name] = dict(tokens=len(alt), common_prefix=prefix, control_tokens=len(base))
    return dict(changes, exact=exact, stops=stops, by_prompt=details)


def direct(step, context, pi=7.0, cycles=583, sd=(774, 22.8)):
    """Blocking libcart path. VR4300 projection and attention loops only."""
    if not step.chunks:
        raise ValueError("direct path needs sector data")
    count = sum(step.chunks)
    sectors = sum(k*n for k, n in enumerate(step.chunks, 1))
    n = step.n_input
    # Replay prompt at actual positions. Steady replay at the requested length.
    span = n*(n+1)//2 if n > 1 else context
    body = 12 * (768*2048 + 4*3*768*512)
    return dict(commands=count, outer=step.outer, bytes=512*sectors,
                sd_ms=(count*sd[0] + sd[1]*sectors)/1000,
                pi_ms=(2*count + 512*sectors/pi)/1000,
                dot_ms=(body*n+768*32000)/32*cycles/93750,
                qk_av_ms=12*768*span*(HALF_QK_CYCLES+HALF_AV_CYCLES)/93750)


def direct_stats(control, context):
    rows = [direct(p, context) for seq in control.values() for p in seq[1:]]
    avg = {key: mean(row[key] for row in rows) for key in rows[0]}
    avg["subtotal_ms"] = sum(v for k, v in avg.items() if k.endswith("_ms"))
    avg["samples"] = len(rows)
    avg["prefill"] = {name: direct(seq[0], 1) for name, seq in control.items()}
    avg["mean_histogram"] = [mean(col) for col in zip(*(
        p.chunks for seq in control.values() for p in seq[1:]), strict=True)]
    return avg
