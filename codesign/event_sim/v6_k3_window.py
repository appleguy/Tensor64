"""Apply an observed K2-ready to V1-ready window once at matching V8 addresses.

V6KC times the CPU-facing envelope. PI activity within it is still an
estimate bounded by the guest's status observations. The two kinds of
time share a calendar, never a sum.
"""
from statistics import median

ROM = "0c096a3597037f2b82d401d24843fbfdf1d21731c6139a8c9d0921b0bda455b2"
PAGE = 131072
# Physical cartridge offsets in the experiment, without the 0x10000000 bus base.
GEOMETRY = (("k2", "k", 2, 0xc1200, 28416, 0x27df00),
            ("k3", "k", 3, 0xc8100, 28416, 0x477f00),
            ("v0", "v", 0, 0xcf000, 52224, 0x641f00),
            ("v1h", "v", 1, 0xe0000, 34816, 0x654300),
            ("v1l", "v", 1, 0xdbc00, 17408, 0x64ff00))
TRANSFERS = {"k3": (28416, "K3 part 1/1 · slot 3+0"),
             "v1h": (34816, "V1 part 1/2 · slot 1+17408"),
             "v1l": (17408, "V1 part 2/2 · slot 1+0")}


def install(cal, obs, mode):
    """Pick the actual steady pair with the median whole-wall difference."""
    if (mode not in ("control", "low") or cal.get("decode_value", {}).get("mode") != "stripe32"
            or cal["scale"] != "s" or cal["value"] != "t" or "prompt_value" in cal):
        raise ValueError("the K3 window needs ordered Stripe32 decode")
    if (obs["evidence"] != "MEASURED-PHYS" or obs["target"] != "v6-k3-color"
            or obs["rom_zhash"] != ROM or obs["hz"] != 46875000
            or obs["terminal"] != "V6KC,END,mode=image_c,cases=12,errors=0,restored=1"):
        raise ValueError("wrong linked K3 window")
    for name, _, _, source, size, dst in GEOMETRY:
        r = obs["geometry"][name]
        if (r["src"], r["dst"], r["bytes"]) != (0x10000000 + source, dst, size):
            raise ValueError("unmatched K/V placement")
    rows = obs["cases"]
    if len(rows) != 12 or "".join(r["arm"] for r in rows) != "cpllpcpcllcp":
        raise ValueError("wrong K/V triplets")
    pairs = []
    for i in (3, 6, 9):
        group = {r["arm"]: r for r in rows[i:i+3]}
        a, b = group["c"], group["l"]
        if a["warmup"] or b["warmup"] or not b["hit"] or b["fallback"]:
            raise ValueError("need a complete observed V1 checkpoint")
        pairs.append((a["counts"]["total"] - b["counts"]["total"], a, b))
    diff = median(k for k, _, _ in pairs)
    _, control, candidate = next(pair for pair in pairs if pair[0] == diff)
    r = control if mode == "control" else candidate
    joint = dict(mode=mode, rom=ROM, ids=[control["id"], candidate["id"]], arm=r["arm"],
                 spans=r["spans"], total=r["counts"]["total"], busy={p:r["pi"][p]["busy"] for p in TRANSFERS})
    return dict(cal, decode_value=dict(cal["decode_value"], joint=joint))


def eligible(tasks, i, landing, slots, block_wire):
    """K2 and V0 must already be owned. Only page-aligned common translations transfer."""
    if slots != 4 or block_wire or not landing or landing[:2] != ("v", 0):
        return False
    if i != 14 or tasks[i][:2] != ("k", 2) or len(tasks) < i + 4:
        return False
    if tasks[i+2][2] != (landing[2:],) or any(n != 1 for _, _, _, n in tasks[i:i+4]):
        return False
    delta = tasks[i][2][0][0] - GEOMETRY[0][3]
    actual = [(kind, band, src - delta, size)
              for kind, band, pieces, _ in tasks[i:i+4] for src, size in pieces]
    return not delta % PAGE and actual == [x[1:5] for x in GEOMETRY]


def play(obs, pi, start, wall, stats, mark, waits, layer, emit):
    """Replace the three consumers and three PI transactions. Preserve the fourth consumer."""
    spans = obs["spans"]
    labels = {"k2": "K2 × row 0 · slot 2 exact Q4", "k3": "K3 × row 0 · slot 3 exact Q4",
              "v_first": "V0 × row 0 · reserved landing ordered FP32 rows 0–31",
              "v_last": "V0 × row 0 · reserved landing ordered FP32 rows 32–63",
              "seam": "V0 row 32 · " + ("PI observation" if obs["arm"] == "l" else "serial control"),
              "exit": "K3 and V1 joint exit"}
    end = start + obs["total"]
    cursor = start
    for name, (left, right) in sorted(spans.items(), key=lambda x:x[1]):
        a, b = start + left, start + right
        if not cursor <= a < b <= end:
            raise ValueError("overlapping K/V observations")
        if a > cursor:
            wall["body_other"] += a - cursor
            mark(cursor, a, ("host_fixed",), "K3/V1 measured gap · resource unresolved")
        cursor = b
        if name in labels:
            resources = ("cpu", "rsp") if name in ("k2", "k3") else ("cpu",)
            term = "attn4" if len(resources) == 2 else "attn8" if name.startswith("v_") else "pi_host"
            wall[term] += b - a
            mark(a, b, resources, labels[name])
            continue
        part, action = name.split("_")
        size, label = TRANSFERS[part]
        label += f" · {size} B"
        if action == "join":
            launch = start + spans[part+"_issue"][1]
            # First status brackets the completion. Never move the measured release or
            # infer that all elapsed time until status was active PI service.
            predicted = launch + pi(size)[1]
            busy = obs["busy"][part]
            landed = min(b, max(a+1, predicted)) if busy else min(a, predicted)
            if launch >= landed:
                raise ValueError("missing K/V wire interval")
            mark(launch, landed, ("pi",), label+" estimated transfer")
            stats["pi_wire"] += landed - launch
            stats["pi_reads"] += 1
            stats["pi_bytes"] += size
            if busy:
                wall["pi_exposed"] += landed - a
                if emit:
                    waits.append(dict(start=a, end=landed, resource="cpu", state="blocked",
                        blocked_by="pi", task=f"L{layer} {label}", cause="Outstanding source read",
                        release=start+spans[part+"_clear"][1], confidence="observed busy, estimated completion"))
                a = landed
        wall["pi_host"] += b - a
        mark(a, b, ("cpu", "pi"), label+" "+action)
    if cursor != end:
        raise ValueError("incomplete K/V interval")
    stats.update(attn4_calls=2, attn8_calls=1, landed_bytes=52224, joint_kv=1)
    return end


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.204
