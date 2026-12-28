"""VR4300 hit-invalidate sets for ordered, read-only V6QT PI landings.

Tags here are physical line addresses. Only single-alias cached CPU reads
allocate them. PI/SP DMA and uncached diagnostics don't. Independently used
addresses can evict these tags but cannot resurrect them. All prior readers
must retire, initial dirty lines must be cleaned, and no cached writer may
touch these buffers. This module prices no cycles or DMA deadlines.
"""
import argparse
import json
from pathlib import Path
import re


LINE, CACHE = 16, 8192
SLOTS = (0x28ab80, 0x64ff00, 0x27df00, 0x477f00, 0x641f00)
LIFT = 0x6b8040  # payload with a leading 64-byte guard, if preissued
Q, V, GROUP = 28416, 52224, 32 * 34
SEG = 8 * GROUP
UNKNOWN = -1  # prior tags unknown, but clean and under exclusive ownership
QK = tuple(f"Q{i}" for i in range(12)) + tuple(f"K{i}" for i in range(4))
O = tuple(f"O{i}" for i in range(12))
# V6QT train index per segment. Only the final fragment releases a band.
# Q0 was prelanded. It runs after V1 high, not when Q1 arrives.
AFTER = (0, 1, 2, 3, None, None, None, 4, 5, 6, 7, 8,
         None, None, 9, 10, 11, None, 12, None, 13, 14, 15, None)


def lines(base, kind):
    """All compulsory weight lines in CPU order. No guard or SP-only lines."""
    if base < 0 or base % LINE or kind not in ("q4", "v"):
        raise ValueError("expected aligned q4 or v landing")
    if kind == "v":
        return range(base, base + V, LINE)
    return tuple(base + 1184 * tile + 1152 + h for tile in range(24) for h in (0, LINE))


def index(address):
    return (address % CACHE) // LINE


class Tags:
    """Last mandatory reader per index, or any old clean tag on entry.

    Each consume() argument is an ordered pass through new PI bytes. Masks
    are computed off-line and applied *before* the first possible CPU use.
    The first access per index can hit an old version. After that access
    the old version at this index cannot survive even if the read missed.
    """

    def __init__(self, entry="clean"):
        if entry not in ("clean", "unknown_clean"):
            raise ValueError("reclaim dirty or shared landings before PI")
        self.tags = [UNKNOWN if entry == "unknown_clean" else None] * (CACHE // LINE)

    def consume(self, ordered):
        first = set()
        required = []
        for addr in ordered:
            if addr < 0 or addr % LINE:
                raise ValueError("unaligned physical line")
            i = index(addr)
            if i not in first and self.tags[i] in (addr, UNKNOWN):
                required.append(addr)
            first.add(i)
            self.tags[i] = addr
        return required


def overlap(before, after):
    """One clean slot, prior consumer completed, no other retained tags."""
    tags = Tags("unknown_clean" if before == "unknown_clean" else "clean")
    if before != "unknown_clean":
        tags.consume(lines(0, before))
    return tags.consume(lines(0, after))


def validate_plan(source):
    """Check the compiled guest's address constants and train order at handoff."""
    def numbers(array):
        match = re.search(r"\b" + array + r"\[\]\s*=\s*\{([^}]+)\}", source)
        if not match:
            raise ValueError("missing V6QT " + array)
        return tuple(int(x, 0) for x in match[1].split(",") if x.strip())

    if numbers("landing") != SLOTS:
        raise ValueError("landing mismatch")
    for key, size in (("Q_BYTES", Q), ("V_BYTES", V), ("TRAIN_GUARD", 64)):
        if not re.search(rf"\b{key}\s*=\s*{size}\b", source):
            raise ValueError("unexpected size of " + key)
    first, train = numbers("first"), numbers("train")
    if (len(train) != 24 or
            first != (0,1,2,3,4,6,7,8,9,10,12,13,14,15,17,18,19,20,22,23,25,26)):
        raise ValueError("unexpected owner or fragment counts")
    readers = {first[i+1] - 1: i for i in range(1, 16)}
    complete = (0,) + tuple(readers.get(n) for n in train[1:])
    if (train[0] != 20 or complete != AFTER or
            train[5] != 21 or train[6] != 22 or train[12] != 23 or
            train[17] != 24 or train[23] != 25 or
            sorted(train) != [i for i in range(26) if i not in (0, 19)]):
        raise ValueError("unexpected complete-band consumer order")


def reads(arm, lifted=False):
    """CPU order through the end of O. PI launch order is deliberately separate."""
    if arm not in ("l", "t"):
        raise ValueError("expected V6QT l or t")

    def qk(i):
        slot = 0 if arm == "t" else i % 4
        base = LIFT if lifted and i == 0 else SLOTS[slot]
        return QK[i], base, lines(base, "q4")

    if arm == "l":
        for i in range(16):
            yield qk(i)
    for band in range(4):
        base = SLOTS[band or 4]
        # V1 high and V3 prefix can be issued before the other pieces.
        # The CPU always waits for the complete mask, then starts at byte 0.
        for j in range(6):
            a = base + j * SEG
            yield f"V{band}", base, range(a, a + SEG, LINE)
            i = AFTER[6 * band + j]
            if arm == "t" and i is not None:
                yield qk(i)
    # O0 joins inside the matched interval. Its CPU reader is outside it.
    for i, name in enumerate(O):
        base = SLOTS[i % 4]
        yield name, base, lines(base, "q4")


def layer(tags, arm, lifted=False):
    """Return actual hit-invalidate ranges as [byte offset, bytes] by owner."""
    plan = {}
    totals = dict(pre=0, timed_qk=0, timed_v=0, post_o=0)
    for name, base, touched in reads(arm, lifted):
        phase = ("pre" if name in ("Q0", "V0") else "post_o" if name[0] == "O"
                 else "timed_v" if name[0] == "V" else "timed_qk")
        need = tags.consume(touched)
        totals[phase] += len(need)
        item = plan.setdefault(name, dict(base=base, ranges=[]))
        runs = item["ranges"]
        for addr in need:
            if runs and sum(runs[-1]) == addr - base:
                runs[-1][1] += LINE
            else:
                runs.append([addr - base, LINE])
    totals["timed"] = totals["timed_qk"] + totals["timed_v"]
    return dict(totals=totals, plan=plan)


def witness(trace):
    """Bind real Q0 and V0 arrivals in the paid b01 control.

    Slot 0 in the trace is a logical index. V0 lives in the private full-size
    landing, even without W8. The late prefix must join the W8 suffix there.
    """
    if (trace["id"], trace["step"], trace["live"], trace["reader"]) != ("b01", 1, 34, "body"):
        raise ValueError("expected the ordered b01 step-1 witness")
    rows = [dict(layer=i, q0=0, w8=0, v0_late=0) for i in range(12)]
    preloads = []
    consumers = [[] for _ in rows]
    half = set()
    for start, end, who, text in trace["spans"]:
        if text == "Preload Q0 in last consumer":
            preloads.append((start, end))
        head = re.match(r"L(\d+) (.*)", text)
        if not head:
            continue
        i, event = head.groups()
        row = rows[int(i)]
        if who == ["pi_owner"] and event.startswith("V0 ") and "W8 issue through clear" in event:
            row["w8"] += int(event.split()[1])
        if event.startswith(("Q0 part ", "V0 part ")) and event.endswith(" B issue"):
            row["q0" if event.startswith("Q0") else "v0_late"] += int(event.split()[-3])
        if event.startswith("Q0 × row"):
            row["q0_start"] = start
        if re.match(r"[QKVO]\d+ × row 0 ", event):
            if event.startswith("V0 × row 0 · reserved landing ordered FP32 rows "):
                if event.endswith("0–31") and i not in half:
                    half.add(i)
                elif event.endswith("32–63") and i in half and consumers[int(i)][-1:] == ["V0"]:
                    half.remove(i)
                    continue
                else:
                    raise ValueError("missing or reordered V0 half")
            consumers[int(i)].append(event.split()[0])
    if half:
        raise ValueError("unjoined V0 half")
    last = 0
    full = list(QK) + ["V0", "V1", "V2", "V3"] + list(O)
    for row, actual in zip(rows, consumers):
        boundary = row["q0_start"]
        n = sum(last <= a < b <= boundary for a, b in preloads)
        if (n > 1 or n*Q + row["q0"] != Q or row["w8"] + row["v0_late"] != V
                or row["w8"] not in (0, 25600, V) or actual != full):
            raise ValueError("missing or duplicate prelanding or changed reader order")
        row["lifted"] = bool(n)
        last = boundary
    if sum(row["lifted"] for row in rows) != len(preloads):
        raise ValueError("unbound terminal Q0")
    return rows


def score(trace=None):
    matrix = {a: {b: len(overlap(a, b)) for b in ("q4", "v")}
              for a in ("q4", "v", "unknown_clean")}
    cases = {}
    metrics = dict(timed_reference_lines=(16 * 48 + 3 * V // LINE),
                   timed_qk_and_v_only_lines=(15 * 48 + 3 * V // LINE),
                   preload_reference_lines=48 + V // LINE, segment_bytes=SEG,
                   shared_preload_lines=48 + CACHE // LINE,
                   once_guarded_claim_lines=(4 * V + Q + 5 * 128) // LINE)
    for old, values in matrix.items():
        for new, count in values.items():
            metrics[f"{old}_to_{new}_lines"] = count
    for entry in ("clean", "unknown_clean", "after_o"):
        cases[entry] = {}
        for arm in ("l", "t"):
            tags = Tags() if entry == "after_o" else Tags(entry)
            if entry == "after_o":
                layer(tags, "l")
            item = layer(tags, arm)
            cases[entry][arm] = item
            for term, n in item["totals"].items():
                metrics[f"{entry}_{arm}_{term}_lines"] = n
    result = dict(metrics=metrics, transition_lines=matrix, cases=cases,
                  slots=SLOTS, lifted_payload=LIFT, guard=64,
                  conservative_preload="Q0 24 two-line trailers and V0 first 8192 bytes, both arms",
                  units="16-byte cached line addresses, no timing inference",
                  scope="exclusive clean single-alias read-only V6QT, PI and SP retired before reuse",
                  reference="15 Q/K, three V and O0 timed, V0 and Q0 prelanded, O0 reader outside")
    if trace is not None:
        rows = witness(trace)
        result["b01"] = rows
        result["b01_scope"] = ("Control. Pre means Q0 and V0 as in V6QT even if partly or wholly "
                               "demanded. Bind dedicated V0, lifted Q0 privately. Exclusive assumes "
                               "no intervening ownership changes. Reclaim any shared staging before PI.")
        retained = Tags()
        for row in rows:
            # Control only. This is not authorization for a grouped path on
            # other cuts, nor proof that expert reuse preserves landing tags.
            for name, state in (("exclusive", retained), ("unknown_clean", Tags("unknown_clean"))):
                row[name] = layer(state, "l", row["lifted"])["totals"]
        metrics["lifted_q0_layers"] = sum(r["lifted"] for r in rows)
        metrics["partial_w8_layers"] = sum(r["w8"] == 25600 for r in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, help="paid b01 ordered Stripe32 decode trace")
    parser.add_argument("--plan", type=Path, help="verify V6QT plan.h before emitting this analysis")
    args = parser.parse_args()
    if args.plan:
        validate_plan(args.plan.read_text())
    trace = json.loads(args.trace.read_text()) if args.trace else None
    print(json.dumps(score(trace), indent=2))


if __name__ == "__main__":
    main()


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.217
