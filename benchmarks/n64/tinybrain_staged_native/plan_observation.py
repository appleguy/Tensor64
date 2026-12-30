"""Join post-handback counters with the live fill masks and selected program."""
import re

PHASE800_FIXTURE = "tinybrain-joint-whole-v6-phase800"
PHASE800_ROM = "208f18a6e8495f72a6c9594c28050d44b83d9818d8b197be3c849d37d58ac0ce"

Q6SCHED_FIXTURE = "tinybrain-joint-whole-v6-q6sched"
Q6SCHED_ROM = "4f9d10be36c4a930b83d917f55ec53b3b829efd560e843691f2223e3fe9a430a"
Q6EQUAL_FIXTURE = "tinybrain-joint-whole-v6-q6equal"
Q6EQUAL_ROM = "c5620d34cbdf4f17d09dafe398f6d2424c76582f9f5071cd054b69a2a24b9a52"

IMEM_DMA_FIXTURE = "tinybrain-joint-whole-v6-imem-dma"
IMEM_DMA_ROM = "0fcc7388b36f416b7852266e76463222e45ad9639c40e51e415aa80a8b5fd288"

IMEM_PAIR_FIXTURE = "tinybrain-joint-whole-v6-imem-pair"
IMEM_PAIR_ROM = "b6a12cfefcd7b06858c03dd99a0aae0cad51dec58c21c13f0fe6123df262fe25"
QI_PAIR_FIXTURE = "tinybrain-joint-whole-v6-qi-pair"
QI_PAIR_ROM = "afa169bc4af7bef2bc7576eb5404a6e661ea5674b496e40d1690022f8ce2f2da"
Q4W_FIXTURE = "tinybrain-joint-whole-v6-q4w"
Q4W_ROM = "d49d087047f34f49a2c9433adbf46979e14648ae0ec43406518d90d95876ce87"
FULL_PAIR_FIXTURE = "tinybrain-joint-whole-v6-full-pair"
FULL_PAIR_ROM = "25117188243f2946a1227b826c2887ae4eb9ec483c25b12b649cd9ec67a4f01d"
TOKEN_CONTROL_FIXTURE = "tinybrain-joint-whole-v6-token-control"
TOKEN_REBIND_FIXTURE = "tinybrain-joint-whole-v6-token-rebind"
TOKEN_MATRIX_CONTROL_FIXTURE = "tinybrain-joint-whole-v6-token-matrixctl"
TOKEN_MATRIX_FIXTURE = "tinybrain-joint-whole-v6-token-matrix"
TOKEN_VO_CONTROL_FIXTURE = "tinybrain-joint-whole-v6-token-voctl"
TOKEN_VO_FIXTURE = "tinybrain-joint-whole-v6-token-vo"
TOKEN_VO_B10_FIXTURE = "tinybrain-joint-whole-v6-token-vo-b10"
TOKEN_VO_OFF_FIXTURE = "tinybrain-joint-whole-v6-token-vo-off"
TOKEN_VO_B10_OFF_FIXTURE = "tinybrain-joint-whole-v6-token-vo-b10-off"
TOKEN_VO_B10_FIXTURES = (TOKEN_VO_B10_FIXTURE, TOKEN_VO_B10_OFF_FIXTURE)
TOKEN_BANK_CONTROL_FIXTURE = "tinybrain-joint-whole-v6-token-bankctl"
TOKEN_BANK_FIXTURE = "tinybrain-joint-whole-v6-token-bank"
TOKEN_FOUR_CONTROL_FIXTURE = "tinybrain-joint-whole-v6-token-fourctl"
TOKEN_FOUR_FIXTURE = "tinybrain-joint-whole-v6-token-four"
TOKEN_ROMS = {
    TOKEN_CONTROL_FIXTURE: "a2948418beebaffc2e9f8fb928139bd453f348b6bda9c5e8b8ab30b341fb4a52",
    TOKEN_REBIND_FIXTURE: "dddedd5a998f28b71ac6a0ff8b510c026f25590c9ab8bacc5f60e2441e03d308",
    TOKEN_MATRIX_CONTROL_FIXTURE: "91a92081d8dd7cc1fead294131590030ef2897d74c6c1c92b59c4d6fde372cf6",
    TOKEN_MATRIX_FIXTURE: "243a25fbd79c72764ebb6c06e091434adb4fe3c8a4c0f4c27cb23e5232b71fe0",
    TOKEN_VO_CONTROL_FIXTURE: "0caa92385d47b2deebbdd41e90a294e1722668216905d16669eab677c8b6d652",
    TOKEN_VO_FIXTURE: "178551ede3a82498e5b41db61144f82b30ad1a5cbafad4d3a770f21369d9230d",
    TOKEN_VO_B10_FIXTURE: "738fe3ee97bb44dbee74462a5175639504b16a13725923adfe83ac42254505f8",
    TOKEN_VO_OFF_FIXTURE: "c9d0674e1b3dae0124ae38206a1739cddc8f13d96059e9c6df6bef8e302cf37c",
    TOKEN_VO_B10_OFF_FIXTURE: "9c6a9c32e20afb9049c075fa3f05de594f8e1ad5006c53b4d731c61bd6718ebd",
    TOKEN_BANK_CONTROL_FIXTURE: "c4e0bbef14fc575eeec403da10749537492fdfa8c958ad1a5a047c29d14edd58",
    TOKEN_BANK_FIXTURE: "caead4a581541464944e8706ae479487e5515244fe8370bd818ec4066d690380",
    TOKEN_FOUR_CONTROL_FIXTURE: "dba1179e6d9d6263b706bc06ff187f72a7aa45345a1bcbf242963705946aed2e",
    TOKEN_FOUR_FIXTURE: "f12434d246154f128848fb312aa44237c61047c05e89f6874c14f11a956bb39f",
}
# Count the early PI ordinals in each sealed bypass template. These
# templates are reused in prefill and decode, with different live fanout.
TOKEN_REBIND_EARLY = (25, 26, 26, 25, 26, 26, 25, 26, 26, 25, 25, 25)
TOKEN_VO_B10_EARLY = (26, 0, 0, 26, 0, 0, 26, 0, 0, 26, 26, 26)
# Ordered layer and matrix IDs from the final sealed whole schedule.
TOKEN_MATRIX_HANDOFFS = (
    (0, 0, 1), (0, 1, 2), (1, 0, 1), (1, 1, 2),
    (2, 0, 1), (2, 1, 2), (3, 0, 1), (3, 1, 2),
    (4, 0, 1), (4, 1, 2), (5, 0, 1), (5, 1, 2),
    (6, 0, 1), (6, 1, 2), (7, 0, 1), (7, 1, 2),
    (8, 0, 1), (8, 1, 2), (9, 0, 1), (9, 1, 2),
    (10, 0, 1), (10, 1, 2), (11, 0, 1), (11, 1, 2),
)
TOKEN_VO_HANDOFFS = (
    (0, 0, 1), (0, 1, 2), (0, 2, 3),
    (1, 0, 1), (1, 1, 2), (1, 2, 3),
    (2, 0, 1), (2, 1, 2), (2, 2, 3),
    (3, 0, 1), (3, 1, 2), (3, 2, 3),
    (4, 0, 1), (4, 1, 2), (4, 2, 3),
    (5, 0, 1), (5, 1, 2), (5, 2, 3),
    (6, 0, 1), (6, 1, 2), (6, 2, 3),
    (7, 0, 1), (7, 1, 2), (7, 2, 3),
    (8, 0, 1), (8, 1, 2), (8, 2, 3),
    (9, 0, 1), (9, 1, 2), (9, 2, 3),
    (10, 0, 1), (10, 1, 2), (10, 2, 3),
    (11, 0, 1), (11, 1, 2), (11, 2, 3),
)
Q6D_FIXTURE = "tinybrain-joint-whole-v6-q6d"
Q6D_TILES = {
    "tinybrain-joint-whole-v6-prompt33-word1": (
        "455fa8f096cf2f4cc227f41d2ba2b9dd8b332aa7addae68714c20c02632cc42b", (1, 32)),
    "tinybrain-joint-whole-v6-prompt33-word16": (
        "0a62511089e7e4dd272560b13d9af766f529cdaef3b9be19c938f691a1e36a2d", (16, 17)),
    "tinybrain-joint-whole-v6-prompt33-word32": (
        "3188c9b838eaff5a3fe626e8599d7b014db428c401f7a2821134a540b3b3cc16", (32, 1)),
    "tinybrain-joint-whole-v6-prompt33-first1": (
        "473747915e2b8442d3bec147f5cc993a4f0871403150a3890bab5830b954a06b", (1, 32)),
    "tinybrain-joint-whole-v6-prompt33-first32": (
        "32c5b86e000de325e1b8118cc2a1d283e752123c53b12af8fd32f99650cd3736", (32, 1)),
    # The event decoder validates the window before passing on the base rows.
    "tinybrain-prompt33-ready16": (
        "e0795060764b72561ba5908813e090a829b06b474be0ed49b898a56273409a64", (16, 17)),
    "tinybrain-prompt33-ready32": (
        "e3decfce78e625764542801e43d50332e87f405b18e0129af17bb13d61bfb8ea", (32, 1)),
    # The totals adapter checks the fanout bins and passes the base rows here.
    "tinybrain-prompt33-totals16": (
        "7c9a49fc74e47402dbd1252a8888524dc2f1ae875b227534f4e2f135c41e4b74", (16, 17)),
    "tinybrain-prompt33-totals32": (
        "c0cc9ea0a6da5f8526943c6bac11fe367153e73a76148ae62217d978b593c275", (32, 1)),
}
Q6D_CONTROL = Q6D_FIXTURE + "-control"
Q6D_AP_ROMS = {
    "tinybrain-q6d-apcpu": "de6c3b798b80f331b63f2b54dad50aaabfbc066c8606e267d702c37c073cb8c5",
    "tinybrain-q6d-aprsp": "e3cafbfd6f55ca38295136c58e7d00922b804eec51d6014247faea71864fc695",
}
Q6D_SHIFT = {
    Q6D_FIXTURE + "shift0": "a20accb81f554b652fe7d842eadd794d716882445b4140f28523001c16b04c48",
    Q6D_FIXTURE + "shift128": "559bc8217a9cc72401f316717143e7a94d82cd30548d2011c8bfc2d3c47b7334",
}
IMEM_ROMS = {
    **Q6D_SHIFT,
    **Q6D_AP_ROMS,
    Q6D_FIXTURE: "bdcd17aae48d5f52bd6741b230ee817fe2593f05808862cce3694d857421c42c",
    Q6D_CONTROL: "ee33c61efd3b86afbbb83739b9f522eb45a85eed444eca445b98fd55e8bb2eaf",
    IMEM_DMA_FIXTURE: IMEM_DMA_ROM,
    IMEM_PAIR_FIXTURE: IMEM_PAIR_ROM,
    QI_PAIR_FIXTURE: QI_PAIR_ROM,
    Q4W_FIXTURE: Q4W_ROM,
    FULL_PAIR_FIXTURE: FULL_PAIR_ROM,
}

SDWAIT_FIXTURE = "tinybrain-joint-whole-v6-sdwait"
SDWAIT_ROM = "1d2935badfcfa6defec6f54cd22927e5757c25b20e1d315f0d53accb62f18f41"

BOTH_ROM = "9c41b9073ac2ce82e16a4ee58ae33d5d88cd840b7b2227405688a360f73b695d"
SD_ROM = "d769498105fce7fb7e1ade12ddc72a62dda7afc75f694088b68d5d071238fc9a"
QI_ROM = "021d64243db437e1750df9f906bc6c27c8121139664a8372709038c094fc63ea"
LOOKAHEAD_ROM = "1453bdca92785bbeabbcf834b4bcd3659551737d769d2e21b7c7f66819be33cb"
OBSERVED_ROM = "b77c539bb27c010a0fdd49b6e049828844de568aae1376f609a27875e3389c7b"


ROLLING_EARLY = {OBSERVED_ROM: False, LOOKAHEAD_ROM: True, QI_ROM: True, SD_ROM: True, BOTH_ROM: True}


def _parse(line, kind, fields):
    names = fields.split()
    row = re.fullmatch("TBDS," + kind + "".join(f",{n}=([0-9]+)" for n in names), line)
    if row is None:
        raise ValueError(f"missing or malformed {kind}")
    return dict(zip(names, map(int, row.groups()), strict=True))


def _scheduled(chunks):
    calls = early = 0
    for chunk in chunks:
        if chunk["backend"] == "compound":
            continue
        if chunk["backend"] != "split":
            raise ValueError("unknown execution path")
        calls += chunk["count"]
        order = chunk["actions"]
        early += sum(a[1] == "SD_ISSUE" and i > 0 and order[i-1][1] == "PI_JOIN_RESTORE"
                     for i, a in enumerate(order))
    return calls, early


SD_FIELDS = "i op path first n sectors ticks peak seq lba len ge10ms"
SD_PATHS = ("singleton", "rolling", "split")
SD_FIRST = ("ready", "pending", "draining")


def _sd_exposure(lines, decode):
    """Attribute waits to the paying operator. A wait can span multiple commands."""
    if isinstance(lines, str):
        lines = lines.splitlines()
    rows = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    stop = next((i for i, s in enumerate(rows) if s.startswith("TBDS,PLAN_DONE,")), -1)
    start = stop
    while start > 0 and rows[start-1].startswith("TBDS,SDWAIT,"):
        start -= 1
    if start <= 0 or start == stop or not rows[start-1].startswith("TBDS,SESSION,"):
        raise ValueError("expected SD waits after handback")
    result = decode(rows[:start] + rows[stop:])
    phases = result["phases"]
    for phase in phases:
        phase["sd_waits"] = []
    last, peaks = (), set()
    for line in rows[start:stop]:
        r = _parse(line, "SDWAIT", SD_FIELDS)
        key = i, op, path, first = (r["i"], r["op"], r["path"], r["first"])
        if (key <= last or i >= len(phases) or op >= len(phases[i]["operators"])
                or path >= len(SD_PATHS) or first >= len(SD_FIRST) or (path == 1 and first == 2)):
            raise ValueError("invalid SD wait group or ordering")
        last = key
        n, peak = r["n"], r["peak"]
        cutoff = result["hz"] // 100
        if (not n or not 1 <= r["len"] <= (56 if path == 1 else 128)
                or not n-1+r["len"] <= r["sectors"] <= n*(56 if path == 1 else 128)
                or not peak <= r["ticks"] <= peak*n or peak >= 2**32
                or r["ge10ms"] > n or bool(r["ge10ms"]) != (peak >= cutoff)
                or r["ticks"] < r["ge10ms"]*cutoff or r["seq"] in peaks
                or not result["session_edges"][i]["posted"] <= r["seq"]
                       < result["session_edges"][i+1]["posted"]):
            raise ValueError("invalid SD wait peak, sector count or tail")
        peaks.add(r["seq"])
        p = phases[i]
        p["sd_waits"].append(dict(r, operator=tuple(p["operators"])[op],
                                  transport=SD_PATHS[path], initial=SD_FIRST[first]))
    for p in phases:
        groups = p["sd_waits"]
        for op, clocks in p["operators"].items():
            if sum(r["ticks"] for r in groups if r["operator"] == op) != clocks["sd"]:
                raise ValueError("SD waits do not partition paying operator")
        ring = p.get("ring", {})
        split = [p["issued"][name] for name in ("dense", "expert")]
        split_calls = sum(x["sd"] for x in split)
        split_bytes = sum(x["bytes"] for x in split)
        serial = p["singleton"]
        counts = ((serial["calls"]-split_calls, serial["bytes"]-split_bytes),
                  (ring.get("posted", 0), ring.get("bytes", 0)), (split_calls, split_bytes))
        for path, expected in enumerate(counts):
            entries = [r for r in groups if r["path"] == path]
            if (sum(r["n"] for r in entries), sum(r["sectors"] for r in entries)*512) != expected:
                raise ValueError("SD wait demands differ from planned path")
        if (sum(r["ticks"] for r in groups if r["path"] == 1) != ring.get("wait", 0)
                or sum(r["ticks"] for r in groups) != p["rail"]["sd"]):
            raise ValueError("SD waits do not partition session")
    return result


def reconcile(lines, split, *, events, decode):
    """decode verifies the exact image and original complete session independently."""
    chunks = split["chunks"]
    if "attention_runs" in split:
        from joint_split_schedule import selected_chunks
        chunks = selected_chunks(split)
    return _join(lines, events, decode, _scheduled(chunks),
                 {g["layer"]: _scheduled(g["chunks"]) for g in split.get("experts", [])})


def _join(lines, events, decode, dense, experts, *, expert_prefix=None):
    if isinstance(lines, str):
        lines = lines.splitlines()
    lines = [s.strip() for s in lines if s.startswith("TB") and s[4:5] == ","]
    if (len(lines) < 5 or not lines[1].startswith("TBDS,START,") or
            lines[2] != "TBDS,PLAN_ARM,grants=1"):
        raise ValueError("missing pre-acquisition marker")
    start = next((i for i, s in enumerate(lines) if s.startswith("TBDS,PLAN_DONE,")), -1)
    stop = next((i for i, s in enumerate(lines) if s.startswith("TBDS,DCACHE,")), -1)
    if (not 2 < start < stop or not lines[start-1].startswith("TBDS,SESSION,") or
            _parse(lines[start], "PLAN_DONE", "events")["events"] != events):
        raise ValueError("incomplete lifecycle or misplaced counters")
    result = decode(lines[:2] + lines[3:start] + lines[stop:])
    phases = result["phases"]
    if stop-start-1 != 3*len(phases):
        raise ValueError("incomplete transfer counters")
    for i, p in enumerate(phases):
        j = start + 1 + i*3
        g = _parse(lines[j], "GRANTS", "i native native_bytes compound compound_bytes")
        if (g["i"], g["native"], g["native_bytes"]) != (
                i, p["copies"], p["pi_bytes"]-p["direct_bytes"]):
            raise ValueError("native issue mismatch")
        calls, size = g["native"]+g["compound"], g["native_bytes"]+g["compound_bytes"]
        exp = p.get("resident_expert", {})
        mask = exp.get("fill", ())
        prefixes = exp.get("prefix", [0]*len(mask))
        issued = {}
        for k, name in enumerate(("dense", "expert")):
            r = _parse(lines[j+k+1], "ISSUE",
                       "i expert sd early bytes ready pi joined used released kept")
            if r["i"] != i or r["expert"] != k or any(
                    r[field] != r["sd"] for field in ("ready","pi","joined","used","released","kept")):
                raise ValueError("unjoined or misattributed transfer")
            if k:
                if "prefix" in exp and expert_prefix is None:
                    raise ValueError("prefix requires the selected retained fill schedule")
                expected = tuple(
                    sum((m & ~prefix).bit_count() * experts.get(layer, (0,0))[n]
                        + (m & prefix).bit_count() * (expert_prefix or {}).get(layer, (0,0))[n]
                        for layer, m, prefix in zip(exp.get("layers", range(len(mask))),
                                                    mask, prefixes, strict=True))
                    for n in range(2)
                )
                available = exp.get("fills", 0), exp.get("fill_bytes", 0)
            else:
                available = tuple(sum(p[group][field] for group in ("resident", "resident_attention"))
                                  for field in ("fills", "fill_bytes"))
                expected = dense if available[0] else (0, 0)
            if ((r["sd"],r["early"]) != expected or r["sd"] > available[0] or
                    r["bytes"] > available[1] or r["bytes"] % 512 or
                    r["bytes"] < r["sd"]*512 or (not r["sd"] and r["bytes"]) or
                    (r["sd"] == available[0] and r["bytes"] != available[1])):
                raise ValueError(f"{name} issue count or transferred bytes differ from plan")
            calls += r["sd"]
            size += r["bytes"]
            issued[name] = r
        if (calls, size) != (p["singleton"]["calls"], p["singleton"]["bytes"]):
            raise ValueError("unassigned singleton traffic")
        p["issued"] = dict(grants=g, **issued)
    result["lifecycle_events"] = events
    return result


BANK_ROMS = {
    "tinybrain-joint-whole-v6-bank2": "8b5fe5de6f1dfa39b0761e4d6e64492a6e5a4a0543c436f61795439a7970475e",
    "tinybrain-joint-whole-v6-bank3": "a616d5e8caa8aabd4efb69bd4b2ce3440d3ce8254629a163364178519e4bf048",
}

# Same four-page schedules and kernels, b10 prompt and decision capacity.
B10_CONTROL = "tinybrain-joint-whole-v6-b10-retain32"
B10_PREFIX = "tinybrain-joint-whole-v6-b10-retain48"
B10_COMMON_CONTROL = "tinybrain-joint-whole-v6-b10-common32"
B10_COMMON_PREFIX = "tinybrain-joint-whole-v6-b10-common48"
B10_RETENTION = {
    B10_COMMON_CONTROL: "8f625ad3ba03710906ece0db46bff253f60e93a2aa2029714e9d3c926118d6aa",
    B10_COMMON_PREFIX: "7830b11b2d138300b5ee8cf19fbb7e0564a5dc003d5de716951924cbd641d2db",
    B10_CONTROL: "f589fb4dc51b0861dacc2d5989c55a440d57e7e1ec1e3fabd660df6fe3acfeb4",
    B10_PREFIX: "da60fb831ffd5c2bc1dcdd7905a0ffc38ba3dde92daaf42369bd9aa645187671",
}

B18_COMMON_CONTROL = "tinybrain-joint-whole-v6-b18-common32"
B18_COMMON_PREFIX = "tinybrain-joint-whole-v6-b18-common48"
B18_RETENTION = {
    B18_COMMON_CONTROL: "501f8b55d586955efaf5cc6a933c392c11ea642d35a7f596f765511a9998f872",
    B18_COMMON_PREFIX: "c82477f51422e9816547f9ddda456c51d37e601d5dbd834609ad40199202fe04",
}
RETENTION = {**B10_RETENTION, **B18_RETENTION}

DENSE_BACKING_ROMS = {
    "tinybrain-joint-whole-v6-token-sdctl": "b970218e1254c4303248e5c0569c35dd65b2cd45ea29badda77d426d62e0c133",
    "tinybrain-joint-whole-v6-token-sdplan": "729ab280e69ebd6f55c76927b3b80821dada9a5aa31e5d9e15ea565a23a7a654",
}
# Both queue depths keep the same deployed 43 prefixes and five full slots.
# The number of guarded pages is a linked property, not a wire measurement.
QUEUE_ROMS = {
    "tinybrain-joint-whole-v6-queue4": "f32b910171d7de079b46256bdb704d49583a438bf644393b397c9c1ad9227156",
    "tinybrain-joint-whole-v6-queue8": "d5830c634a19fe709df6abdf58ae742ce82755c6d9dd705ed6def2b98b13e572",
}
Q6D_QUEUE_PAIR = {
    "tinybrain-joint-whole-v6-q6dqueue4": ("18a7f7e0722af2380aebfa0364b95d8b61cc1f2712d0bd5cdb5c293115e3ad9c", 4),
    "tinybrain-joint-whole-v6-q6dqueue8": ("e0cac499b3a20f593a5e4298fd4549d1558e3b9e3f16f8164647db92af38d6ea", 8),
}
QUEUE_PAIR = {
    **Q6D_QUEUE_PAIR,
    "tinybrain-joint-whole-v6-queuepair4": ("d47c8751e0950e05d463e3a6ae9aee4509f5bc6ac186f1de2d918cb63f16105c", 4),
    "tinybrain-joint-whole-v6-queuepair8": ("01148015adeecfd2ad2c213b5243af793990b3488cb84819a933458a264cc1ac", 8),
}
PARTIAL_FIXTURE = "tinybrain-joint-whole-v6-token-partial"
PARTIAL_ROM = "f49ba3adbb698f4332d63315ef2c4305001a4173bf94d9d1b881b89cb834d723"
PARTIAL_PLACEMENT = "c0e77e3d36233e67f9c50ea04805ab34f3b381e4efcd5ce53ca6e3267d6523e8"


def _split_decoder():
    try:
        from tinybrain_joint_whole_v6_log import _split
    except ModuleNotFoundError:
        from pathlib import Path
        from runpy import run_path
        _split = run_path(str(Path(__file__).with_name("joint_whole_v6_receipt.py")))["_split"]
    return _split


def decode_dense_backing(lines, *, physical, rom_zhash, placement_pin=None,
                         early_pi=True, suffix_early=None, expert_prefix=None, offset=0x300, q6_down=False,
                         prompt=23):
    """Decode the shared strict split schedule used by the dense backing pair."""
    _split = _split_decoder()
    return _join(
        lines, 17,
        lambda raw: _split(raw, physical, rom_zhash, early_pi=early_pi, offset=offset,
                           attention_handoffs=TOKEN_VO_HANDOFFS,
                           placement_pin=placement_pin, suffix_early=suffix_early,
                           q6_down=q6_down, prompt=prompt),
        (692, 641), dict.fromkeys(range(12), (28, 26)),
        expert_prefix=expert_prefix,
    )


Q6D_VC = {
    "tinybrain-joint-whole-v6-q6dvc-base": ("6dea44bb0accfc3eff65a16d06e47d33c0045faba42b687a18112e533876f5f5", 0),
    "tinybrain-joint-whole-v6-q6dvc-both": ("5c42518f8ef827571cd18837cde314bbe4b8519b6099f8a0de1e652e9bcb14af", 3),
}

Q6D_T4 = {
    **Q6D_VC,
    "tinybrain-joint-whole-v6-q6dt4-base": ("180f9664a56a82d0e24dba9fdb3224c3fcafe9d4832eda07889bd344553d007a", 0),
    "tinybrain-joint-whole-v6-q6dt4-attn": ("4d7d0689553673b850c6cd7c368efc30eb2094be6bdbad98fbe47f8184c8a80a", 1),
    "tinybrain-joint-whole-v6-q6dt4-expert": ("31c15116a78444d5ee80f725e2f6aa55f035e14b8327342ab79195083164f17d", 2),
    "tinybrain-joint-whole-v6-q6dt4-both": ("7ab49af2a0c98585c286287870af265aefde63e8abbd3e65ab515c3c5a5c3355", 3),
}


def _t4_witness(rows, mode):
    # A set bit j witnesses submit(j+1) after join(j), before payload use(j).
    # The ordinary schedule cuts after Q7, Q11, K3, V3 and O7.
    mask = 0x7fffffff
    if not mode & 1:
        mask ^= sum(1 << j for j in (7, 11, 15, 19, 27))
    if len(rows) != 12:
        raise ValueError("T4 requires all twelve predicting-tile layers")
    for layer, r in enumerate(rows):
        qo = 12 * (1 if layer == 11 else 23)
        if r != dict(mode=mode, l=layer, joined=0xffffffff, used=0xffffffff,
                     released=0xffffffff, early=mask, q=qo, k=92, v=92, o=qo):
            raise ValueError("T4 layer, schedule or projection coverage mismatch")
    return rows


Q6D_T5 = {
    **{name: (pin, 16 if mode & 2 else 8) for name, (pin, mode) in Q6D_T4.items()},
    "tinybrain-joint-whole-v6-q6dt5x8": ("2f5104375456db7bb72d0f95023398fa4221dc1011e19f0356c194dacbcd9b1b", 8),
    "tinybrain-joint-whole-v6-q6dt5x16": ("6715a88b830cb4fe2e7e4dddbe82f4a7e72f7342fc17526e3e0d726b3ffb5f9f", 16),
}

# Deployed packed model, per-layer gate and down base LBAs and down sectors.
_T5_BANDS = (
    (16194584, 16179320, 53), (16228876, 16218220, 37), (16263168, 16252512, 37),
    (16302068, 16286804, 53), (16336360, 16325704, 37), (16370652, 16359996, 37),
    (16409552, 16394288, 53), (16443844, 16433188, 37), (16478136, 16467480, 37),
    (16517036, 16501772, 53), (16555936, 16540672, 53), (16594836, 16579572, 53),
)


def _t5_witness(rows, states, result):
    # Match the actual prefill slot order. Packet 8 is gate 4, packet 24 is down 8.
    expected = []
    for slot, item in enumerate(result["placement"]["slots"]):
        layer = item["layer"]
        expert = result["waves"][layer]["next"][item["rank"]]
        if not (result["phases"][1]["resident_expert"]["fill"][layer] >> expert & 1):
            continue
        gate, down, sectors = _T5_BANDS[layer]
        expected.extend(((slot, layer, expert, 7, gate + (8*expert + 4)*56, 56),
                         (slot, layer, expert, 23, down + (12*expert + 8)*sectors, sectors)))
    order = ("post", "use", "release") if states == 16 else ("use", "release", "post")
    for row, key in zip(rows, expected, strict=True):
        if row["states"] != states or tuple(row[k] for k in ("slot", "l", "e", "band", "lba", "n")) != key:
            raise ValueError("T5 boundary differs from prefill placement or model")
        if any(row[k] >= 1 << 32 for k in ("join", *order)):
            raise ValueError("T5 Count out of range")
        a, b, c = ((row[k] - row["join"]) & 0xffffffff for k in order)
        if not 0 < a < b < c < 1 << 31:
            raise ValueError("T5 boundary event order")
    return rows


Q6D_VALUE = {
    "tinybrain-joint-whole-v6-q6dv-a": ("856ffdce57498ee3e8c3b3a1942c6cccafdfabfc6aef575dca3f686447a0aa06", 0),
    "tinybrain-joint-whole-v6-q6dv-b": ("db05001d55d0173ddba312793d0e491acd0463404851540579b35ae9a54e6630", 1),
    "tinybrain-joint-whole-v6-q6dv-c": ("227378f9823658b93b12f98c4e3583e4d067b66acdac84749c25be80387504b0", 2),
}


def _value_witness(rows, mode, result):
    for row, phase in zip(rows, result["phases"][1:], strict=True):
        i = phase["i"]
        # Each matrix includes four 64-row bands, even at the last layer.
        # The packet-ready to project-return interval nests in the matrix.
        if ((row["mode"], row["i"], row["matrices"], row["bands"], row["jobs"])
                != (mode, i, 12, 48, 48 * (23 if i == 1 else 1)) or
                not 0 < row["body"] < row["total"] <= phase["operators"]["attention"]["wall"]):
            raise ValueError("VALUE arm, coverage or nested Count mismatch")
    return rows


# Directly lowered programs emit QUEUE and aggregate observations only.
# No runtime T4/T5/V arm or selector-specific records exist in these links.
Q6D_SELECTED = {
    "tinybrain-joint-whole-v6-choosev-arenaf": ("e59c858841dfe06d7f7644e3d2d1e57a180f2506311c9f487b85a1d8d5d966bd", 641, 26),
    "tinybrain-joint-whole-v6-choosev-arenap": ("e96cf35620bbeae2cc032094fda0126bf939e9ce1176484c641d214977941213", 641, 26),
    "tinybrain-joint-whole-v6-choosev-full": ("0204f2219f44c238b254729aa8bd1ef69cb6b4330b619501535b4654695356f7", 641, 26),
    "tinybrain-joint-whole-v6-choosev-limited": ("90ecec3135044509a506690b113730f7f452b095bafd98d51f37d472c8d1d081", 641, 26),
}

# The profiler checks and removes QW handoff rows before base decoding.
QW_HANDOFF = {
    "tinybrain-qw-handoff-700": ("735fc9df48ea6a7daa79eb756ac10eb10ab7a37be4e74e8a6d405e459e11af17", 0x700),
    "tinybrain-qw-handoff-zero": ("df7cabc521031b1cd2dbbe69457b5809f1b4e4a1dd9006837e8e79e15c181e62", 0),
}

Q6D_FULL_QUEUE = {
    **{name: (pin, 4) for name, (pin, _) in QW_HANDOFF.items()},
    **{name: (pin, 4) for name, (pin, _, _) in Q6D_SELECTED.items()},
    **{name: (pin, 4) for name, (pin, _) in Q6D_VALUE.items()},
    **{name: (pin, 4) for name, (pin, _) in Q6D_T5.items()},
    "tinybrain-joint-whole-v6-q6dfull4": ("060e4205135fa062b74cb80bf016e7e91f7046d8040915c6075ce7ec57413d48", 4),
    "tinybrain-joint-whole-v6-q6dfull8": ("c7b116bd0df62173a94890f0e6f05f37eb2430faa37e8e74e3e73658ef57d51c", 8),
}


def _queue_witness(lines, active, t5=None, t4=None, value=None, *, serial=False):
    rows = lines.splitlines() if isinstance(lines, str) else lines
    lines = [s.strip() for s in rows if s.startswith("TB") and s[4:5] == ","]
    i = next((i for i, s in enumerate(lines) if s.startswith("TBDS,SESSION_EDGE,")), -1)
    # Consume the arm's post-quiescence measurements backwards from QUEUE.
    for records, tag, fields in (
            (value, "VALUE", "mode i matrices bands jobs body total"),
            (t5, "T5", "states slot l e band lba n join post use release"),
            (t4, "T4", "mode l joined used released early q k v o")):
        if records is None or i < 2:
            continue
        start = i-1
        while start and lines[start-1].startswith(f"TBDS,{tag},"):
            start -= 1
        records.extend(_parse(row, tag, fields) for row in lines[start:i-1])
        del lines[start:i-1]
        i = start+1
    if i < 2 or not lines[i-2].startswith("TBDS,RPI,"):
        raise ValueError("queue witness missing before first session edge")
    queue = _parse(lines.pop(i-1), "QUEUE", "active mask peak")
    if not serial and queue != dict(active=active, mask=(1 << active)-1, peak=active):
        raise ValueError("unexpected rolling depth or page use")
    return lines, queue


ROUTER_PREFILL = {
    "tinybrain-router-prefill-control": ("f7a672acb55ef4ab92b1726bad2b28b7e2ef7fc9552c10668bf43f143c2f6baf", 0),
    "tinybrain-router-prefill-active": ("7fca3d1d2da3649712343e60a653bda3db4ba95cae69c6626461e60b47a14731", 1),
}


# ROM, prefill tile lengths, selected layer bits, dense and expert early counts.
# These links use the selected schedules without the experimental V/T4/T5 rows.
ROUTER_CHOICE = {
    "tinybrain-router-choice-b10-auto": ("8178d55c88e39b71325c9cfe4e80e89cd2139da63a8ad8a7102bf572ba737928", (25,), 0x7ff, 641, 26),
    "tinybrain-router-choice-b10-cpu": ("f8f0561be9e3f18870ad1cff1543c91d93cdd3f16bc63926cb64b0eb7e315da0", (25,), 0, 581, 24),
    "tinybrain-router-choice-b10-selected": ("56526b6ac9a472d501880810412ac727993bc5712d76c98ef4a5298469ae30e8", (25,), 0x7ff, 581, 24),
    "tinybrain-router-choice-b18-cpu": ("e7fefaf9e416d48a48b24231bd12d49ad1799f641e7fff8e3a7c79ed5026a27b", (23,), 0, 581, 24),
    "tinybrain-router-choice-b18-selected": ("bc7b989f691aa1de4682716c8ba58078e18a2cc3a677ff2d07ea238ae4d90126", (23,), 0x7ff, 581, 24),
    "tinybrain-router-choice-fold-cpu": ("18606ea9903e3e9d2c1eb0166e49e44b674ef4ccb50f1941f6bb557e10f2fd67", (23,), 0, 641, 26),
    "tinybrain-router-choice-fold-selected": ("0b456612e596fd417776599d2afa6ff5f2bdd4459274882cffbc6ca46199a338", (23,), 0x7ff, 641, 26),
}


Q6H = {
    "tinybrain-router-q6h-ordinary": ("5c5a41e845058d1f37d309e64de504bd1b99d060b65af1a670674bf1b0035709", False),
    "tinybrain-router-q6h-resident": ("ab432afe5e71db6a0dac19c563d1faab24a9e64047d6b83f4f9d2c08a3fde86f", True),
}


def _q6h_rows(lines, hot):
    try:
        import q6d_observe
    except ModuleNotFoundError:
        from pathlib import Path
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tinybrain_packed_kernels"))
        try:
            import q6d_observe
        finally:
            sys.path.pop(0)
    terminal = re.match(r"TBDS,END,prompt=23,steps=([0-3]),", lines[-1])
    if not terminal:
        raise ValueError("missing Q6H terminal")
    rows = q6d_observe.validate(lines, end=int(terminal[1])+2, hot=hot)
    ids = next((i for i,r in enumerate(lines) if r.startswith("TBDS,IDS,")), -1)
    start = ids - len(rows)
    if start <= 0 or not lines[start-1].startswith("TBDS,AP,") or any(
            not r.startswith("TBDS,Q6H,") for r in lines[start:ids]):
        raise ValueError("misplaced Q6H records")
    return lines[:start] + lines[ids:], rows


ROUTER_PREP = {
    "tinybrain-router-prep-dual": ("9550be77891d881341d204447d0979f861d66d3cf3a648255621dcac0aec7cf5", 1),
    "tinybrain-router-prep-pi6": ("7fcb7a4a49e3ad2986bf4a1b0a60fd803a0e63937e61f583d77dbdfb72484a2e", 1),
    "tinybrain-sw-placement-conflict2": ("aa940750c7dca5653d1db967852ba572c4a1f42785e4c259fea4f780fe7cf238", 1),
    "tinybrain-sw-placement-clear2": ("fa7d6fbe8eea177487f441ce77d0627e2d633d16d2eef77f5468033bfea79d83", 1),
    "tinybrain-router-prep-attn6": ("73b6d57d2afeecb42c7245daede589819753f4651b1dc2d270eda2273203a28c", 1),
    "tinybrain-router-prep-pack6": ("5629963efded68f630a0ab271b67f486c2d17068cb5f1f072bcebe31e9aee904", 1),
    "tinybrain-router-prep-make": ("4afc7fdb76ba2ef0d6039dfb5010569ff470755b8e4619f195f423d9b28dd655", 1),
    "tinybrain-router-prep-cpu": ("acb0e316f06186770c5629860c2217efbbc3680606e40b6362048ff6f3f63404", 0),
    "tinybrain-router-prep-selected": ("56dd349dcbaad41356878a79e506d618af2c2dc044ed16dd5bec02d97fafdc65", 1),
    # The CPU observer strips and checks CPUMETA/CPUSPAN before this base receipt.
    "tinybrain-router-prep-profile": ("ee8c22fb14c9cf1bc2d42093ede3b34254baea9852dc392e8ed783ce9b9c15ed", 1),
}


# Full-slot rank prior uses a different PLACE stream even with identical linked storage.
B10_PRIOR33 = "tinybrain-router-b10-prior33"
B10_PRIOR33_PLACEMENT = "1092a4aacfa6e02c5baccda76e8c5b67148f2bb20be41b019ea115117bfce486"
B10_VIEW = {
    "tinybrain-router-b10-prior32": ("7cd00965996f50886ac902290a17243eb25c396193b61b21d4376d646654cc99", 1),
    B10_PRIOR33: ("c8a865f777ba92476988ec6685e8a8655768fcb0138890bf179782b141853e2f", 1),
    "tinybrain-router-b10-conflict": ("04216c9c90b5a9444d69add83ea6cb069fdae7e8ef73635729f5d5e8ec49db9b", 1),
    "tinybrain-router-b10-clear": ("365d553ff825e52902d79af5fec1d068acfbc40268e34443aa3008e90fa608e4", 1),
    "tinybrain-router-b10-copy": ("95d71cebb90df84e8ec780d85f250c3fd19b9729689a97a76875e3bea45f86dc", 0),
    "tinybrain-router-b10-view": ("cfc135b5ef4b1625fe42ff2188341ba8f84195b705855973bc2e04cc135bd061", 1),
}

FIRST_DOWN = {
    "tinybrain-router-first-down": ("a069884b24c6ba2a2043d141cc4be7ef30fb165ccbf5f3f6c452fcf975a1fe64", 1),
    "tinybrain-router-first-down-cpu": ("6c1f7cdf60ca8e86e0d5cce146f13e0ac6e43305bff5f21075fd80897bc27e77", 0),
}

GATE_PREP = {
    "tinybrain-router-gate-shadow": ("c4b70203efe24fbd0626e7dd1dcbc0f5892bb0eecf8c729e9e2ffa48b1fa8bf1", 0),
    "tinybrain-router-gate-cpu": ("00d7db410856ec1ebb5ce6dd0fae9099039b7ab5b7a939471050665e82cd705f", 1),
    "tinybrain-router-gate-rsp": ("9933fd5cfb7eaf8649812de198661e8ef08d0a662394e4f5e9475f8ed3f0b543", 2),
}

DOWN_PREP = {
    **{name: (pin, 1) for name, (pin, _) in GATE_PREP.items()},
    **FIRST_DOWN,
    "tinybrain-router-prep-view-down": ("0576f7754f3e0bebc649ab032a6a75522024d3f542c67076e94d0b3697aae643", 1),
    "tinybrain-router-prep-view-down-cpu": ("7046bf3f25f5ff3143c6ca397d5d33c76bf9ccb9e80dfd1eb51b9d67e6a44cda", 0),
}

# Warm resident Q/K/V/O and head issue order. Expert and cold schedules are fixed.
B18_DENSE = {
    "tinybrain-router-b18-early800": ("076d51c6e2244578046c8891d18a4417a5eab29722b727a221f6ff1fa4fa8912", True, 0x800),
    "tinybrain-router-b18-early0": ("cdc516728fda414da1ebea3c806150bbae8b72cf3596a3cef8448c17445e91e9", True, 0),
    "tinybrain-router-b18-serial700": ("dbd30bd2e426fb7c853dc491fbcc0d679c568325be76ce82ac8ede53eab6bf54", False, 0x700),
    "tinybrain-router-b18-serial0": ("86c3a100655f3ca5cf862d7e11cba6f86328c258fb2e093863f6ae94b0b1a389", False, 0),
}

ROUTER_VIEW = {
    "tinybrain-router-b18-jv000": ("253615ae4980fb8aadd7273a5e359ec0831d755d7f4c256a153c4aa260374b0b", 1),
    **{name: (pin, 1) for name, (pin, _, _) in B18_DENSE.items()},
    **{name: (pin, 1) for name, (pin, _) in DOWN_PREP.items()},
    **B10_VIEW,
    "tinybrain-router-b18-rh048": ("c8a16ac9d1fd097b825a82b00a4768dd5aa92caef7a4abee6b281af49660692a", 1),
    "tinybrain-router-b18-rh108": ("e88965a0de5ed83a45459ded303e05a9006c1195837f861e956c1e40195c4d73", 1),
    "tinybrain-router-b18-empty540": ("421b2655943bdfab8e2664700babbac1a0e1c98f65f47dcaf7ce294690d6e431", 1),
    "tinybrain-router-b18-loop440": ("659c8cbbc5888e264deb410d26e3dadc89e7637208a4de002558e5ac2c5d6d3d", 1),
    "tinybrain-router-b18-loop340": ("1e4c4bbdf466573c922b9f9ac55d39cc06573f3468baf32ed78bf1b1e1f9326e", 1),
    "tinybrain-router-b18-hold460": ("cf017cc633c95f58fc354ee6711c39535092698eedf79864d91e96a75fb55756", 1),
    "tinybrain-router-b18-conflict": ("7ce85e9af02c55dcdbda65dc597d546ed9b35c9f5878ae7da03bbeff875afd85", 1),
    "tinybrain-router-b18-clear": ("d3d64db683cc0280a66a64fd3b855a9937463fcceeeb4b9e00e7fa1614877c5d", 1),
    "tinybrain-router-ordinary-view": ("33eb20014378f4148b20771640b3f5129a312f9a770e21ece02b100d70d6b357", 1),
    "tinybrain-router-ordinary-copy": ("fba60898fcfad7bd83a1d01d0371017df44edc9d82b7b2aeb93434c97229828a", 0),
    "tinybrain-router-prep-copy": ("c0d0ea30b2a9cc92d836026d082c38d9055047f587604dd9cbb23e60f1c67d37", 0),
    "tinybrain-router-prep-view": ("a3808fdebd1d08c6b6495eeed5d0d6728a18d989a074c09fca105d2790dd8588", 1),
    "tinybrain-router-prep-view-dual": ("2b0f6a3a0293c517672f9046fb35734bf744267ad995f9f97a445599d5c8293b", 1),
}


def _native_views(lines, direct, *, b10=False, b42=False, linked_prompt=None, dense=None):
    """Preserve actual copy counters. The older transport decoder counts all native joins."""
    pattern = r"TBDS,END,prompt=25,steps=([0-9]|1[01])," if b10 else r"TBDS,END,prompt=23,steps=([0-3]),"
    if b42:
        pattern = r"TBDS,END,prompt=24,steps=([0-2]),"
    if linked_prompt is not None:
        pattern = rf"TBDS,END,prompt={linked_prompt},steps=([0-9]|1[01]),"
    terminal = re.match(pattern, lines[-1])
    if not terminal or not lines[-3].startswith("TBDS,IDS,"):
        raise ValueError("missing router view terminal")
    steps = int(terminal[1])
    start = len(lines)-3-12*steps
    marker = "TBDS,RID,l=11," if b10 or b42 or linked_prompt is not None else "TBDS,AP,"
    if start <= 0 or not lines[start-1].startswith(marker):
        raise ValueError("incomplete native router rows")
    result = []
    for k, line in enumerate(lines[start:-3]):
        row = _parse(line, "RVIEW", "i l direct ids row21")
        ids = [(row["ids"] >> shift) & 31 for shift in (15, 10, 5, 0)]
        if ((row["i"], row["l"], row["direct"]) != (2+k//12, k%12, direct)
                or row["ids"] >= 1<<20 or max(ids) >= 24 or len(set(ids)) != 4
                or row["row21"] >= 1<<32 or (row["row21"] & 0x7f800000) == 0x7f800000):
            raise ValueError("invalid warm router mode, rank or boundary score")
        result.append(dict(row, ids=ids))
    clean = lines[:start] + lines[-3:]
    for j, line in enumerate(clean):
        if not line.startswith("TBDS,PHASE,"):
            continue
        phase = _parse(line, "PHASE", "i ticks calls sectors copies bytes")
        if phase["i"] < 2:
            continue
        if dense is not None:
            expected = (1 + dense[phase["i"]]["chunks"], 630 + dense[phase["i"]]["cold"])
        else:
            expected = (50-24*direct, 962166-884736*direct)
        if (phase["copies"], phase["bytes"]) != expected:
            raise ValueError("warm native copy accounting")
        if direct:
            # Project only for the old reader's calls = packed + native invariant.
            # Restore physical fields after its grant and transfer checks.
            clean[j] = line.split(",copies=")[0] + ",copies=50,bytes=962166"
    return clean, result


OP6_FIXTURE = "tinybrain-router-prep-op6"
OP6_ROM = "47875da2850ebaa50c5a05d998fd31757918ee391b91fe558bba2110ea3e99c5"
CROSS_FIXTURE = "tinybrain-router-prep-cross"
CROSS_ROM = "f3404dc0cc89582077dbe1162a7fd772ec31aaf71bd93a63a37e72ae585a694e"
CROSS_OFF_FIXTURE = "tinybrain-router-prep-cross-off"
CROSS_OFF_ROM = "c60d2dd5a0843f1de55eff68922489e4fa65313f93ba37347c427859acfcb3cc"
CROSS_LINKS = {CROSS_FIXTURE: (CROSS_ROM, 27), CROSS_OFF_FIXTURE: (CROSS_OFF_ROM, 26)}
OP6_FIELDS = ("i l e w src release begin end eligible tail seen head ready enter issue status "
              "poll busy idle ack restore ret consume s seq page slot wait admit")


def _cross_records(lines):
    ids = next((k for k, line in enumerate(lines) if line.startswith("TBDS,IDS,")), -1)
    indices = [k for k, line in enumerate(lines) if line.startswith("TBDS,CROSS,")]
    if not indices or indices != list(range(indices[0], ids)):
        raise ValueError("expected CROSS block immediately before IDS")
    rows = [_parse(lines[k], "CROSS", "i post claim sectors issue wait span") for k in indices]
    return lines[:indices[0]] + lines[ids:], rows


def _check_cross(result, rows):
    # Layer-zero OP6 samples are a subset of the all-layer carried fills.
    sampled = {}
    for r in result["op6"]:
        if r["src"] == 1:
            if r["tail"] > r["release"] or r["enter"] > r["wait"]:
                raise ValueError("CROSS descriptor outside carry window")
            sampled[r["i"]] = sampled.get(r["i"], 0) + r["enter"] - r["release"]
    for i, (r, p) in enumerate(zip(rows, result["phases"][1:], strict=True), 1):
        fills = p["resident_expert"]["fill"]
        count = sum(m.bit_count() for m in fills)
        sectors = sum(m.bit_count()*band[2] for m, band in zip(fills, _T5_BANDS, strict=True))
        if (r["i"], r["post"], r["claim"], r["sectors"]) != (i, count, count, sectors):
            raise ValueError("CROSS counts disagree with live fills")
        issue, wait, span = r["issue"], r["wait"], r["span"]
        gate, down = p["operators"]["gate"], p["operators"]["down"]
        if (any(bool(t) != bool(count) for t in (issue, wait, span))
                or issue > min(p["singleton"]["select"], gate["rail"]-gate["sd"]-gate["pi"])
                or wait > min(p["singleton"]["wait"], down["sd"])
                or span < sampled.get(i, 0) or issue + span + wait > p["ticks"]):
            raise ValueError("CROSS timing outside nested rails or phase")
    result["cross"] = rows


def _check_cross_off(result, rows):
    for phase, row in zip(result["phases"][1:], rows, strict=True):
        if row["i"] != phase["i"] or any(value for key, value in row.items() if key != "i"):
            raise ValueError("expected zero CROSS counters in every posting-OFF phase")
    for row in result["op6"]:
        if row["src"] == 1 and not row["enter"] <= row["tail"] <= row["wait"]:
            raise ValueError("posting-OFF fill must publish at ordinary DOWN demand")
    result["cross"] = rows


def _op6_records(lines):
    ids = next((k for k, line in enumerate(lines) if line.startswith("TBDS,IDS,")), -1)
    indices = [k for k, line in enumerate(lines) if line.startswith("TBDS,OP6,")]
    if not indices or indices != list(range(indices[0], ids)) or len(indices) > 28:
        raise ValueError("expected OP6 block immediately before IDS")
    rows = [_parse(lines[k], "OP6", OP6_FIELDS) for k in indices]
    return lines[:indices[0]] + lines[ids:], rows


def _check_op6(result, rows):
    """Match each visit to live fanout. The first HEAD is sampled on demand."""
    phases = result["phases"]
    expected = {(w["phase"], e): source for w in result["waves"]
                if w["phase"] in (1, 2) and w["layer"] == 0
                for source, mask in enumerate(("bypass", "fill", "hit"))
                for e in range(24) if w[mask] & (1 << e)}
    batches, activation, last = [0]*3, [0]*3, [0]*3
    descriptors = set()
    phase = 1
    for r in rows:
        i, e = r["i"], r["e"]
        if (i not in (1, 2) or i < phase or r["l"] or r["w"] != batches[i] or
                expected.pop((i, e), None) != r["src"] or max(r.values()) >= 2**32):
            raise ValueError("OP6 batch does not match live layer zero")
        phase = i
        batches[i] += 1
        def ordered(names):
            stamps = [r[k] for k in names.split()]
            return min(stamps) > 0 and stamps == sorted(stamps)
        if (not ordered("release begin end eligible enter issue poll idle ack restore ret consume")
                or r["end"] <= r["begin"] or r["eligible"] != r["end"]
                or last[i] > r["release"] or r["consume"] > phases[i]["ticks"]
                or r["slot"] > 1 or r["status"] & 5 != 1 or r["busy"] > 1):
            raise ValueError("OP6 invalid activation or first PI")
        last[i] = r["consume"]
        activation[i] += r["end"] - r["begin"]
        if r["src"] == 2:
            if any(r[k] for k in "admit tail wait seen ready head s seq page".split()):
                raise ValueError("OP6 resident hit carried SD fields")
        else:
            key = i, r["s"], r["seq"]
            if (key in descriptors or not r["s"] or r["page"] >= 4 or
                    not ordered("admit tail wait seen ready issue") or r["head"] > r["seq"]+4):
                raise ValueError("OP6 invalid SD descriptor")
            descriptors.add(key)
    if expected:
        raise ValueError("incomplete OP6 coverage")
    for i in range(1, min(len(phases), 3)):
        op = phases[i]["operators"]["activation"]
        if not 0 < activation[i] <= op["wall"] - op["reader"]:
            raise ValueError("OP6 exceeds activation span")
    result["op6"] = rows


def _check_first_down(result, rows):
    """Match each sampled ticket to one actual warm bypass, never a resident hit."""
    pending = {(w["phase"], w["layer"], expert)
               for w in result["waves"] if w["phase"] >= 2
               for expert in range(24) if w["bypass"] & (1 << expert)}
    waits = [0] * len(result["phases"])
    for row in rows:
        i, layer, expert = row["i"], row["l"], row["e"]
        key = i, layer, expert
        if (key not in pending or row["w"] >= 4 or
                row["n"] != (53 if layer in (0, 3, 6, 9, 10, 11) else 37) or
                row["status"] & 5 != 1 or row["head"] > row["seq"] + 4):
            raise ValueError("first down ticket disagrees with warm bypass or controller")
        pending.remove(key)
        waits[i] += row["sd"]
    if pending or any(waits[i] > result["phases"][i]["operators"]["down"]["sd"]
                      for i in range(2, len(waits))):
        raise ValueError("incomplete first down coverage or excessive SD wait")


def _gate_rows(lines, mode):
    """The three arms share the same cut after the router releases its page."""
    start = next((i for i, line in enumerate(lines) if line.startswith("TBDS,GPREP,")), -1)
    end = next((i for i, line in enumerate(lines) if line.startswith("TBDS,DPREP,")), -1)
    if start < 0 or not 1 <= end - start <= 4:
        raise ValueError("missing gate preparation block")
    rows = []
    for phase, line in enumerate(lines[start:end], 1):
        row = _parse(line, "GPREP", "i mode rows shadow loads joined ticks")
        count = 11*23+1 if phase == 1 else 12
        expected = (phase, mode, count, count if mode == 0 else 0,
                    count if mode == 2 else 0, count)
        if (tuple(row[k] for k in ("i", "mode", "rows", "shadow", "loads", "joined"))
                != expected or not 0 < row["ticks"] < 1 << 32):
            raise ValueError("invalid gate preparation mode, rows, loads or clocks")
        rows.append(row)
    return lines[:start] + lines[end:], rows


def _down_rows(lines, rsp):
    """The b18 down clock nests in owner 7, independently of attention AP."""
    terminal = re.match(r"TBDS,END,prompt=23,steps=([0-3]),", lines[-1])
    end = next((i for i, line in enumerate(lines) if line.startswith("TBDS,AP,")), -1)
    if not terminal or end < 1 + int(terminal[1]):
        raise ValueError("missing down preparation block")
    start = end - 1 - int(terminal[1])
    rows = []
    for phase, line in enumerate(lines[start:end], 1):
        row = _parse(line, "DPREP", "i q4 half tq4 thalf loads joined")
        # Four choices per position. The sixth HALF layer uses only the last position.
        q4, half = (6*23*4, (5*23+1)*4) if phase == 1 else (24, 24)
        if ((row["i"], row["q4"], row["half"], row["loads"], row["joined"]) !=
                (phase, q4, half, rsp*(q4+half), q4+half) or
                not all(0 < row[k] < 1 << 32 for k in ("tq4", "thalf"))):
            raise ValueError("invalid down preparation owner counts, loads or clocks")
        rows.append(row)
    return lines[:start] + lines[end:], rows


def _prep_rows(lines, selected):
    """Decode the preparation block against the masks emitted for this link."""
    try:
        from tinybrain_activation_choice_log import validate as check
    except ModuleNotFoundError:
        from pathlib import Path
        from runpy import run_path
        module = Path(__file__).resolve().parents[1]/"tinybrain_packed_kernels"/"activation_choice.py"
        check = run_path(str(module))["validate"]
    terminal = re.match(r"TBDS,END,prompt=23,steps=([0-3]),", lines[-1])
    if not terminal:
        raise ValueError("missing preparation terminal")
    # Only the predicting position needs L11 O. Its preparation stays on CPU
    # while the other 23 V/O boundaries defer their first SD issue.
    masks = [[0]*3 for _ in range(4)]
    if selected:
        masks = [[4095,4095,2047]] + [[4095]*3 for _ in range(3)]
    return check(lines, {"mode": selected, "masks": masks}, int(terminal[1]))


def _router_rows(lines, mode, tiles=()):
    # Ordered layer pairs follow all XPI rows. A nibble per position
    # distinguishes CPU-only (0), rejected candidate (1), and certified (2).
    i = next((i for i, s in enumerate(lines) if s.startswith("TBDS,IDS,")), -1)
    schedule = [(t, l, n) for t,n in enumerate(tiles or (23,)) for l in range(11)]
    schedule.append((schedule[-1][0],11,1))
    start = i-2*len(schedule)
    if start < 1 or not lines[start-1].startswith("TBDS,XPI,"):
        raise ValueError("missing router prefill rows")
    result = []
    for k,(tile,layer,n) in enumerate(schedule):
        pos = start+2*k
        row = _parse(lines[pos], "RT", "l mode n pack cert rsp rescore cpu accept reject full loads load_ticks close")
        selected = (mode >> (12*tile+layer)) & 1 if tiles else mode
        match = re.fullmatch(f"TBDS,RID,l={layer},ids=([0-9a-f]+)", lines[pos+1])
        if (not match or len(match[1]) != 6*n or
                (row["l"],row["mode"],row["n"]) != (layer,selected,n)):
            raise ValueError("router prefill layer or row count")
        words = [int(match[1][j:j+6],16) for j in range(0,6*n,6)]
        outcomes = [word >> 20 for word in words]
        ids = [[(word >> shift) & 31 for shift in (15,10,5,0)] for word in words]
        if (any(max(r)>=24 or len(set(r))!=4 for r in ids) or max(outcomes)>2 or
                row["accept"]!=outcomes.count(2) or row["reject"]!=outcomes.count(1) or
                row["full"]!=n-row["accept"] or bool(row["full"])!=bool(row["cpu"])):
            raise ValueError("invalid router ranks or fallback counts")
        rescored = row["accept"]+row["reject"]
        if (row["loads"]!=int(bool(rescored)) or bool(rescored)!=bool(row["load_ticks"]) or
                bool(row["rescore"])!=bool(rescored) or row["load_ticks"]>row["rsp"] or
                (row["rsp"] and not row["cert"]) or (row["cert"] and not row["pack"]) or
                bool(row["close"])!=bool(row["rsp"]) or
                ((not selected or n==1) and row["pack"])):
            raise ValueError("unexpected router activation or nested cost")
        if tiles:
            row.update(tile=tile, attempted=bool(row["pack"]))
        result.append(dict(row, ids=ids, outcomes=outcomes))
    del lines[start:i]
    return result


def _check_router(result, rows):
    waves = [w for w in result["waves"] if w["phase"]==1]
    for w, r in zip(waves, rows, strict=True):
        fanout = [0]*24
        for ranks in r["ids"]:
            for e in ranks:
                fanout[e] += 1
        if (w["layer"]!=r["l"] or w["fanout"]!=fanout or
                w.get("tile",0)!=r.get("tile",0)):
            raise ValueError("router IDs disagree with prefill expert demand")
    router = result["phases"][1]["operators"]["router"]
    # load_ticks is nested inside rsp. The CPU and rescore brackets both
    # apply on a certificate rejection, at different times.
    elapsed = sum(r[key] for r in rows for key in ("pack","cert","rsp","rescore","cpu","close"))
    if elapsed > router["wall"]-router["reader"]:
        raise ValueError("router costs exceed non-reader time")
    result["router_prefill"] = rows


FIRST_COLLECTION = "tinybrain-joint-whole-v6-q6d-b42"
FIRST_ROM = "eda144b502730682d98327b18946cdf6e5711b0013ba302f72fb5ff7eb63e90a"
B50_FIXTURE = "tinybrain-joint-whole-v6-q6d-b50"
B50_ROM = "e1fb9be512d4ec9d35947cf0bd3f020e7e543b4bdf8a0f498867b9dbff138cd0"

B50_SERIAL_FIXTURE = B50_FIXTURE + "-serial-head"
B50_SERIAL_ROM = "08de7a95aec68ddea8a36b51fd645ac60b740b614b3dd5e136bb19186078f9c0"


FULL_HEAD_FIXTURE = FIRST_COLLECTION + "-head"
FULL_HEAD_ROM = "e6e53c1caef1ec8d11485ae19a25b4f6ebc9b489d07c62a1bcbc9ef42de4d8d8"

TRANSITION_FIXTURE = FIRST_COLLECTION + "-probe"
TRANSITION_ROM = "94adf6f678ad1a39586b883881d46f448040462e7381248472e4f6fee8507f03"
CAL_FIELDS = ("i kind l e j slot src epoch lba sd pi valid seq admit tail wait seen head "
              "ready issue status poll busy idle ack restore enter fold")


def _transition_records(lines):
    offsets = [i for i, line in enumerate(lines) if line.startswith(("TBDS,CALCLK,", "TBDS,CAL,"))]
    ids = next((i for i, line in enumerate(lines) if line.startswith("TBDS,IDS,")), -1)
    if not offsets or offsets != list(range(offsets[0], ids)):
        raise ValueError("missing or misplaced transition readings")
    clock = _parse(lines[offsets[0]], "CALCLK", "hz pairs cost")
    if clock["hz"] != 46875000 or clock["pairs"] != 32 or clock["cost"] >= 2**32:
        raise ValueError("invalid transition clock calibration")
    rows = [_parse(lines[k], "CAL", CAL_FIELDS) for k in offsets[1:]]
    return lines[:offsets[0]] + lines[ids:], dict(clock=clock, rows=rows)


def _check_transition(result, probe):
    rows = probe["rows"]
    waves = [w for w in result["waves"] if w["phase"] == 2 and w["bypass"]]
    kinds = ([0] if waves else []) + ([1] if len(result["phases"]) > 2 else [])
    if [(r["i"],r["kind"],r["j"]) for r in rows] != [(2,k,j) for k in kinds for j in (0,1)]:
        raise ValueError("transition readings disagree with live phase coverage")
    if not rows:
        return
    ticks = result["phases"][2]["ticks"]
    for r in rows:
        j = r["j"]
        if (max(r.values()) >= 2**32 or r["busy"] > 1 or r["status"] & 5 != 1
                or r["epoch"] != rows[0]["epoch"]):
            raise ValueError("invalid transition status")
        stamps = [r[k] for k in "issue poll idle ack restore enter fold".split()]
        if not r["kind"]:
            # A layer has at most three pinned slots for four routed experts.
            # Layer zero therefore always begins the warm bypass observations.
            if (r["l"] != waves[0]["layer"] or r["l"] != 0 or r["e"] >= 24 or
                    r["e"] != (waves[0]["bypass"] & -waves[0]["bypass"]).bit_length()-1 or
                    r["lba"] != (16194584, 16205486)[j] + r["e"]*448 or
                    r["src"] != 0x12000800 + j*0x8000 or r["slot"] or
                    (r["sd"], r["pi"], r["valid"]) != (28672,28672,28416) or
                    r["seq"] != rows[0]["seq"]+j or r["head"] > rows[0]["seq"]+2):
                raise ValueError("invalid bypass transition identity")
            stamps = [r[k] for k in "admit tail wait seen ready".split()] + stamps
        elif (r["slot"] != j or r["lba"] != 16137953 + j*128 or
              r["src"] != 0x10800800 + j*65536 or (r["pi"],r["valid"]) != (65536,65520) or
              any(r[k] for k in "l e sd seq admit tail wait seen head ready".split())):
            raise ValueError("invalid resident transition identity")
        if min(stamps) <= 0 or stamps != sorted(stamps) or stamps[-1] > ticks:
            raise ValueError("incomplete or unordered transition")
    for a,b in zip(rows[::2], rows[1::2], strict=True):
        if not a["kind"]:
            if not (a["tail"] <= b["admit"] <= b["tail"] <= a["wait"] and
                    a["fold"] <= b["wait"] and a["head"] <= b["head"]):
                raise ValueError("invalid bypass descriptor order or early landing reuse")
        elif not a["restore"] <= b["issue"] <= a["enter"] <= a["fold"] <= b["poll"]:
            raise ValueError("second head PI does not bracket first consumer")
    if waves and rows[1]["fold"] > rows[2]["issue"]:
        raise ValueError("head issued before bypass folded")


def _first_collection(lines, physical, rom_zhash, *, transition=False, head_only=False,
                      prompt=24, decision_cap=None, dense_keep=None, serial_head=False):
    lines, queue = _queue_witness(lines, 4, serial=True)
    if transition:
        lines, probe = _transition_records(lines)
    if dense_keep is not None:
        lines, dense, water, copies = _dense_block(lines, dense_keep)
    else:
        dense = None
    lines, views = _native_views(lines, 0, b42=decision_cap is None,
                                 linked_prompt=prompt if decision_cap is not None else None,
                                 dense=dense)
    ranks = _router_rows(lines, 0, (prompt,))
    split = _split_decoder()
    result = _join(lines, 17, lambda raw: split(
        raw, physical, rom_zhash, early_pi=False, offset=0x700, prompt=prompt,
        q6_down=True, dense_early=False, serial=not transition,
        transition=transition, head_only=head_only, decision_cap=decision_cap,
        native_retained=dense_keep == 1, serial_head=serial_head), (0, 0), {})
    if transition:
        _check_transition(result, probe)
        result["transition"] = probe
    _check_router(result, ranks)
    warm = [w for w in result["waves"] if w["phase"] >= 2]
    for w, row in zip(warm, views, strict=True):
        if ((w["phase"], w["layer"]) != (row["i"], row["l"]) or
                w["fanout"] != [int(e in row["ids"]) for e in range(24)]):
            raise ValueError("warm ranks disagree with actual demand")
    # The four-page table rotates only on bypass. Every cold retained
    # transfer is compound. Only the probe issues a second descriptor.
    used = any(p["ring"]["posted"] for p in result["phases"][1:])
    if queue != dict(active=4, mask=15 if used else 0, peak=(1+int(transition))*int(used)):
        raise ValueError("unexpected serial rolling depth or page use")
    result.update(queue=queue, router_view=views)
    if dense is not None:
        for p in result["phases"][1:]:
            i = p["i"]
            p["native_calls"], p["native_useful_bytes"] = p["copies"], p["bytes"]
            p["copies"], p["bytes"] = copies[i]
            p["dense_native"] = dense[i]
        result["water"] = water
    return result


B50_DENSE = {
    B50_FIXTURE + "-dense-view": ("6a5298dee9c2b8e4540645610ae5baf1a60497abf6345f87d9077d3ec6f58513", 0),
    B50_FIXTURE + "-dense-keep": ("ed4368cecac72b85300f2e91ba401944ad7aaa325f3ad17430d27856787010a3", 1),
}


def _dense_block(lines, keep):
    start = next((i for i, row in enumerate(lines) if row.startswith("TBDS,DENSE,")), -1)
    end = next((i for i, row in enumerate(lines) if row.startswith("TBDS,WATER,")), -1)
    terminal = re.fullmatch(r"TBDS,END,prompt=22,steps=([0-9]|1[01]),stop=[01],bad=0,drain=1,release=1",
                            lines[-1])
    if (not terminal or start <= 0 or end - start != 1 + int(terminal[1])
            or not lines[start-1].startswith("TBDS,RID,l=11,")
            or not lines[end+1].startswith(("TBDS,RVIEW,", "TBDS,IDS,"))):
        raise ValueError("misplaced or incomplete native dense block")
    water = _parse(lines[end], "WATER", "keep bss limit heap sp samples")
    if (water["keep"] != keep or water["bss"] != 0x80439e90
            or not water["bss"] <= water["heap"] <= water["limit"] <= 0x80800000
            or not water["heap"] < water["sp"] <= 0x80800000
            or water["samples"] < 37*(end-start)):
        raise ValueError("invalid native dense sampled memory bounds")
    dense = {}
    for i, row in enumerate(lines[start:end], 1):
        d = _parse(row, "DENSE", "i reads hits fills chunks bytes useful cold")
        warm = keep and i > 1
        expected = (i, 37, 37, 0, 0, 0, 961536, 0) if warm else (
            i, 37, 0, 37, 49, 980480, 0, 961536)
        if tuple(d.values()) != expected:
            raise ValueError("native dense accounting differs from sealed extents")
        dense[i] = d
    clean = lines[:start] + lines[end+1:]
    copies = {}
    for j, line in enumerate(clean):
        if not line.startswith("TBDS,PHASE,"):
            continue
        p = _parse(line, "PHASE", "i ticks calls sectors copies bytes")
        if p["i"] in dense:
            d = dense[p["i"]]
            actual = (22, 22*630) if p["i"] == 1 else (1, 630)
            if (p["copies"], p["bytes"]) != actual:
                raise ValueError("native dense actual bounce counters")
            copies[p["i"]] = actual
            # Legacy transfer checks use PHASE copies as the number of native joins.
            clean[j] = line.split(",copies=")[0] + (
                f",copies={actual[0]+d['chunks']},bytes={actual[1]+d['cold']}")
    return clean, dense, water, copies


CLOCK_FIXTURE = "tinybrain-joint-whole-v6-q6d-b42-clock"
CLOCK_ROM = "361fd7c4890bd21c5989d081ec9d2f46b51b54a51fca5a6470650379707e8cb3"


def _clock_block(lines):
    """Check transport completeness. DP timing is scored from the preserved raw wire."""
    tags = ("KPH", "KPB", "KPA", "KPD", "KPE")
    start = next((i for i, row in enumerate(lines) if row.startswith("TBDS,KPH,")), None)
    if start is None:
        return lines, None
    end = next((i for i, row in enumerate(lines) if row.startswith("TBDS,IDS,")), -1)
    if end <= start + 1:
        raise ValueError("misplaced clock block")
    header = re.fullmatch(r"TBDS,KPH,v=1,i=2,origin=([0-9a-fA-F]{8}),n=([0-9]+),"
                          r"cap=4096,total=([0-9]+),halt=([0-9]+),stamp=([0-9]+),"
                          r"drop=([0-9]+),anchors=([0-9]+)", lines[start])
    if header is None:
        raise ValueError("malformed clock header")
    count, total, halted, stamped, dropped, anchors = map(int, header.groups()[1:])
    if count != min(total, 4096) or count + dropped != total or not stamped <= halted <= total:
        raise ValueError("invalid clock counts")
    trailer = _parse(lines[end-1], tags[-1], "n anchors")
    if trailer != dict(n=count, anchors=anchors):
        raise ValueError("clock trailer disagrees with header")
    bins = [_parse(row, tags[1], "k total halt stamp") for row in lines[start+1:start+7]]
    if ([row["k"] for row in bins] != list(range(1, 7))
            or any(not row["stamp"] <= row["halt"] <= row["total"] for row in bins)
            or [sum(row[key] for row in bins) for key in ("total", "halt", "stamp")]
               != [total, halted, stamped]):
        raise ValueError("clock kernel bins disagree with header")
    anchor_start = start + 7
    chunks_start = anchor_start + anchors
    if chunks_start > end - 1:
        raise ValueError("truncated clock anchors")
    for index, row in enumerate(lines[anchor_start:chunks_start]):
        if not re.fullmatch(rf"TBDS,KPA,j={index},at=[0-9]+"
                            r"(?:,lo=[0-9a-fA-F]{8},dp=[0-9a-fA-F]{8},hi=[0-9a-fA-F]{8},"
                            r"status=[0-9a-fA-F]{8})", row):
            raise ValueError("invalid clock anchor")
    records = 0
    for row in lines[chunks_start:end-1]:
        chunk = re.fullmatch(rf"TBDS,KPD,j={records},data=((?:[0-9a-fA-F]{{48}}){{1,4}})", row)
        if chunk is None:
            raise ValueError("invalid clock data chunk")
        records += len(chunk[1]) // 48
    if records != count:
        raise ValueError("clock record count disagrees with header")
    return lines[:start] + lines[end:], dict(
        phase=2, records=count, total=total, halted=halted, stamped=stamped,
        dropped=dropped, anchors=anchors, kernels=bins)


def validate(lines, *, physical=True, rom_zhash, fixture=None):
    """Streamed scorer for the measured build. No plan files required on the host."""
    if fixture in B50_DENSE or any(pin == rom_zhash for pin, _ in B50_DENSE.values()):
        pin, keep = B50_DENSE.get(fixture, (None, None))
        if pin != rom_zhash or keep is None:
            raise ValueError("b50 native dense fixture and linked ROM disagree")
        return _first_collection(lines, physical, rom_zhash, head_only=True,
                                 prompt=22, decision_cap=11, dense_keep=keep)
    if fixture == B50_SERIAL_FIXTURE or rom_zhash == B50_SERIAL_ROM:
        if fixture != B50_SERIAL_FIXTURE or rom_zhash != B50_SERIAL_ROM:
            raise ValueError("b50 serial head fixture and linked ROM disagree")
        return _first_collection(lines, physical, rom_zhash, head_only=True,
                                 prompt=22, decision_cap=11, serial_head=True)
    if fixture == B50_FIXTURE or rom_zhash == B50_ROM:
        if fixture != B50_FIXTURE or rom_zhash != B50_ROM:
            raise ValueError("b50 fixture and linked ROM disagree")
        return _first_collection(lines, physical, rom_zhash, head_only=True,
                                 prompt=22, decision_cap=11)
    if fixture == CLOCK_FIXTURE or rom_zhash == CLOCK_ROM:
        if fixture != CLOCK_FIXTURE or rom_zhash != CLOCK_ROM:
            raise ValueError("clock fixture and linked ROM disagree")
        clean, clock = _clock_block(lines)
        result = _first_collection(clean, physical, rom_zhash)
        if (clock is not None) != bool(result["ids"]["steps"]):
            raise ValueError("clock block disagrees with warm phase coverage")
        result["clock_probe"] = clock
        return result
    if fixture == FULL_HEAD_FIXTURE or rom_zhash == FULL_HEAD_ROM:
        if fixture != FULL_HEAD_FIXTURE or rom_zhash != FULL_HEAD_ROM:
            raise ValueError("full head fixture and linked ROM disagree")
        return _first_collection(lines, physical, rom_zhash, head_only=True)
    if fixture == TRANSITION_FIXTURE or rom_zhash == TRANSITION_ROM:
        if fixture != TRANSITION_FIXTURE or rom_zhash != TRANSITION_ROM:
            raise ValueError("transition fixture and linked ROM disagree")
        return _first_collection(lines, physical, rom_zhash, transition=True)
    if fixture == FIRST_COLLECTION or rom_zhash == FIRST_ROM:
        if fixture != FIRST_COLLECTION or rom_zhash != FIRST_ROM:
            raise ValueError("first collection fixture and linked ROM disagree")
        return _first_collection(lines, physical, rom_zhash)
    if fixture in Q6D_TILES or any(pin == rom_zhash for pin, _ in Q6D_TILES.values()):
        if fixture not in Q6D_TILES or Q6D_TILES[fixture][0] != rom_zhash:
            raise ValueError("33-token tile order and linked ROM disagree")
        tiles = Q6D_TILES[fixture][1]
        _split = _split_decoder()
        return _join(lines, 17, lambda raw: _split(
            raw, physical, rom_zhash, early_pi=True, offset=0x700,
            prompt=33, tiles=tiles, q6_down=True),
            (692, 637), dict.fromkeys(range(12), (28, 24)))
    if fixture in RETENTION or rom_zhash in RETENTION.values():
        if fixture not in RETENTION or RETENTION[fixture] != rom_zhash:
            raise ValueError("retention fixture and linked ROM disagree")
        prefix = fixture in (B10_PREFIX, B10_COMMON_PREFIX, B18_COMMON_PREFIX)
        prompt = 23 if fixture in B18_RETENTION else 25
        return decode_dense_backing(
            lines, physical=physical, rom_zhash=rom_zhash, prompt=prompt, offset=0x480,
            placement_pin=PARTIAL_PLACEMENT if prefix else None,
            early_pi=(26,)*12, suffix_early=(11,)*12 if prefix else None,
            expert_prefix=dict.fromkeys(range(12), (16, 15)) if prefix else None,
        )
    partial = {PARTIAL_FIXTURE: PARTIAL_ROM, **QUEUE_ROMS,
               **{name: pair[0] for name, pair in QUEUE_PAIR.items()}}
    if fixture in partial or rom_zhash in partial.values():
        if fixture not in partial or partial[fixture] != rom_zhash:
            raise ValueError("partial expert fixture and linked ROM disagree")
        queue = None
        if fixture in QUEUE_PAIR:
            lines, queue = _queue_witness(lines, QUEUE_PAIR[fixture][1])
        result = decode_dense_backing(
            lines, physical=physical, rom_zhash=rom_zhash, placement_pin=PARTIAL_PLACEMENT,
            offset=0x480, early_pi=(26,)*12, suffix_early=(11,)*12,
            expert_prefix=dict.fromkeys(range(12), (16, 15)), q6_down=fixture in Q6D_QUEUE_PAIR,
        )
        if queue is not None:
            result["queue"] = queue
        return result
    if fixture in DENSE_BACKING_ROMS or rom_zhash in DENSE_BACKING_ROMS.values():
        if DENSE_BACKING_ROMS.get(fixture) != rom_zhash:
            raise ValueError("dense SD fixture and linked ROM disagree")
        return decode_dense_backing(lines, physical=physical, rom_zhash=rom_zhash)
    attention_handoffs = ()
    queue = None
    value_mode = 2 if fixture in Q6D_VC else Q6D_VALUE.get(fixture, (None, None))[1]
    value = [] if value_mode is not None else None
    t4 = [] if fixture in Q6D_T4 else None
    t5 = [] if fixture in Q6D_T5 else None
    router = None
    prep = None
    choice = ROUTER_CHOICE.get(fixture)
    view = ROUTER_VIEW.get(fixture)
    if fixture in Q6H or any(pin == rom_zhash for pin, _ in Q6H.values()):
        if fixture not in Q6H or Q6H[fixture][0] != rom_zhash:
            raise ValueError("Q6H link mismatch")
        selected = 1
        choice = (rom_zhash, (23,), 0x7ff, 618, 26)
    elif fixture == OP6_FIXTURE or rom_zhash == OP6_ROM:
        if fixture != OP6_FIXTURE or rom_zhash != OP6_ROM:
            raise ValueError("OP6 link mismatch")
        selected = 1
        choice = (rom_zhash, (23,), 0x7ff, 618, 26)
    elif fixture in CROSS_LINKS or any(pin == rom_zhash for pin, _ in CROSS_LINKS.values()):
        if fixture not in CROSS_LINKS or CROSS_LINKS[fixture][0] != rom_zhash:
            raise ValueError("CROSS link mismatch")
        selected = 1
        choice = (rom_zhash, (23,), 0x7ff, 618, CROSS_LINKS[fixture][1])
    elif view or any(pin == rom_zhash for pin, _ in ROUTER_VIEW.values()):
        if not view or view[0] != rom_zhash:
            raise ValueError("native view link mismatch")
        selected = 1
        choice = ((rom_zhash, (25,), 0x7ff, 641, 26) if fixture in B10_VIEW
                  else (rom_zhash, (23,), 0x7ff, 618, 26))
    elif fixture in ROUTER_PREP or any(pin == rom_zhash for pin, _ in ROUTER_PREP.values()):
        if fixture not in ROUTER_PREP or ROUTER_PREP[fixture][0] != rom_zhash:
            raise ValueError("attention preparation and linked ROM disagree")
        pin, selected = ROUTER_PREP[fixture]
        choice = (pin, (23,), 0x7ff, 618 if selected else 641, 26)
    if choice or any(v[0] == rom_zhash for v in ROUTER_CHOICE.values()):
        if not choice or choice[0] != rom_zhash:
            raise ValueError("selected router and linked ROM disagree")
        lines, queue = _queue_witness(lines, 4)
        if fixture in Q6H:
            lines, q6h = _q6h_rows(lines, Q6H[fixture][1])
        if fixture in CROSS_LINKS:
            lines, cross = _cross_records(lines)
        if fixture == OP6_FIXTURE or fixture in CROSS_LINKS:
            lines, op6 = _op6_records(lines)
        if fixture in FIRST_DOWN:
            import down_request16_receipt
            lines, first = down_request16_receipt.decode(lines)
        if fixture in GATE_PREP:
            lines, gate_rows = _gate_rows(lines, GATE_PREP[fixture][1])
        if fixture in DOWN_PREP:
            lines, down_rows = _down_rows(lines, DOWN_PREP[fixture][1])
        if view:
            lines, view_rows = _native_views(lines, view[1], b10=fixture in B10_VIEW)
        if ((view and fixture not in B10_VIEW) or fixture in ROUTER_PREP or fixture in Q6H
                or fixture == OP6_FIXTURE or fixture in CROSS_LINKS):
            prep = _prep_rows(lines, selected)
            lines = prep["clean_lines"]
        router = _router_rows(lines, choice[2], choice[1])
        early_pi, offset = True, 0x700
        if fixture in B18_DENSE:
            offset = B18_DENSE[fixture][2]
    elif fixture in ROUTER_PREFILL or any(pin == rom_zhash for pin, _ in ROUTER_PREFILL.values()):
        if fixture not in ROUTER_PREFILL or ROUTER_PREFILL[fixture][0] != rom_zhash:
            raise ValueError("router fixture and linked ROM disagree")
        lines, queue = _queue_witness(lines, 4)
        router = _router_rows(lines, ROUTER_PREFILL[fixture][1])
        early_pi, offset = True, 0x700
    elif fixture in Q6D_FULL_QUEUE or any(pin == rom_zhash for pin, _ in Q6D_FULL_QUEUE.values()):
        if fixture not in Q6D_FULL_QUEUE or Q6D_FULL_QUEUE[fixture][0] != rom_zhash:
            raise ValueError("whole expert queue and linked ROM disagree")
        lines, queue = _queue_witness(lines, Q6D_FULL_QUEUE[fixture][1], t5, t4, value)
        early_pi = True
        offset = QW_HANDOFF[fixture][1] if fixture in QW_HANDOFF else 0x700
    elif fixture == SDWAIT_FIXTURE or rom_zhash == SDWAIT_ROM:
        if fixture != SDWAIT_FIXTURE or rom_zhash != SDWAIT_ROM:
            raise ValueError("SD wait fixture and linked ROM disagree")
        early_pi, offset = True, 0x700
    elif fixture in BANK_ROMS:
        if rom_zhash != BANK_ROMS[fixture]:
            raise ValueError("bank fixture and linked ROM disagree")
        early_pi, offset = True, 0
    elif fixture in TOKEN_ROMS or rom_zhash in TOKEN_ROMS.values():
        if TOKEN_ROMS.get(fixture) != rom_zhash:
            raise ValueError("whole-token fixture and linked ROM disagree")
        early_pi = (TOKEN_REBIND_EARLY if fixture in
                    (TOKEN_REBIND_FIXTURE, TOKEN_MATRIX_CONTROL_FIXTURE, TOKEN_MATRIX_FIXTURE)
                    else True)
        if fixture in TOKEN_VO_B10_FIXTURES:
            early_pi = TOKEN_VO_B10_EARLY
        if fixture in (TOKEN_MATRIX_FIXTURE, TOKEN_VO_CONTROL_FIXTURE):
            attention_handoffs = TOKEN_MATRIX_HANDOFFS
        elif fixture in (TOKEN_VO_FIXTURE, TOKEN_VO_B10_FIXTURE,
                         TOKEN_BANK_CONTROL_FIXTURE, TOKEN_BANK_FIXTURE,
                         TOKEN_FOUR_CONTROL_FIXTURE, TOKEN_FOUR_FIXTURE):
            attention_handoffs = TOKEN_VO_HANDOFFS
        offset = 0x300
    elif fixture in IMEM_ROMS or rom_zhash in IMEM_ROMS.values():
        if IMEM_ROMS.get(fixture) != rom_zhash:
            raise ValueError("planned IMEM DMA fixture and linked ROM disagree")
        early_pi = True
        offset = 0x300 if fixture == FULL_PAIR_FIXTURE else 0x700
    elif fixture == Q6EQUAL_FIXTURE or rom_zhash == Q6EQUAL_ROM:
        if fixture != Q6EQUAL_FIXTURE or rom_zhash != Q6EQUAL_ROM:
            raise ValueError("equal-layout stock Q6 fixture and linked ROM disagree")
        early_pi, offset = True, 0x700
    elif fixture == Q6SCHED_FIXTURE or rom_zhash == Q6SCHED_ROM:
        if fixture != Q6SCHED_FIXTURE or rom_zhash != Q6SCHED_ROM:
            raise ValueError("scheduled Q6 fixture and linked ROM disagree")
        early_pi, offset = True, 0x700
    elif fixture == PHASE800_FIXTURE or rom_zhash == PHASE800_ROM:
        if fixture != PHASE800_FIXTURE or rom_zhash != PHASE800_ROM:
            raise ValueError("phase800 fixture and linked ROM disagree")
        early_pi, offset = True, 0x800
    elif rom_zhash in ROLLING_EARLY:
        early_pi, offset = ROLLING_EARLY[rom_zhash], 0x700
    else:
        raise ValueError("TBDS observation requires the observed ROM")
    _split = _split_decoder()
    # These counts apply to this link only. Tests derive them from the selected
    # schedule and verify the streaming decoder against generic reconcile().
    prompt = 25 if fixture in TOKEN_VO_B10_FIXTURES else 23

    dense_early = 641 if t4 is not None and Q6D_T4[fixture][1] & 1 else 581
    expert_early = 26 if t5 is not None and Q6D_T5[fixture][1] == 16 else 24

    if fixture in Q6D_SELECTED:
        _, dense_early, expert_early = Q6D_SELECTED[fixture]
    if choice:
        prompt = sum(choice[1])
        dense_early, expert_early = choice[3:]

    def decode(rows):
        return _join(rows, 17, lambda raw: _split(
            raw, physical, rom_zhash, early_pi=early_pi, offset=offset,
            placement_pin=B10_PRIOR33_PLACEMENT if fixture == B10_PRIOR33 else None,
            dense_early=fixture not in B18_DENSE or B18_DENSE[fixture][1],
            attention_handoffs=attention_handoffs, prompt=prompt,
            tiles=choice[1] if choice and len(choice[1])>1 else (),
            q6_down=(router is not None or fixture == Q6D_FIXTURE or fixture in Q6D_FULL_QUEUE
                     or fixture in Q6D_SHIFT or fixture in Q6D_AP_ROMS)),
                     (692, dense_early), dict.fromkeys(range(12), (28, expert_early)))

    result = _sd_exposure(lines, decode) if fixture == SDWAIT_FIXTURE else decode(lines)
    if value is not None:
        result["value"] = _value_witness(value, value_mode, result)
    if t4 is not None:
        result["t4"] = _t4_witness(t4, Q6D_T4[fixture][1])
    if t5 is not None:
        result["t5"] = _t5_witness(t5, Q6D_T5[fixture][1], result)
    if router is not None:
        _check_router(result, router)
    if view:
        for phase in result["phases"][2:]:
            op = phase["operators"]["router"]
            if (op["reads"], op["chunks"], op["sectors"]) != (12,24,1740):
                raise ValueError("router native fragments")
            if view[1]:
                phase["copies"] -= 24
                phase["bytes"] -= 884736
            phase.update(native_view_calls=24*view[1], native_view_bytes=890880*view[1])
        result["router_view"] = view_rows
    if prep is not None:
        for row, phase in zip(prep["rows"], result["phases"][1:], strict=True):
            op = phase["operators"]["attention"]
            if row["tq"] + row["tv"] + row["to"] > op["wall"] - op["reader"]:
                raise ValueError("preparation exceeds non-reader attention time")
        result["attention_prep"] = prep["rows"]
    if fixture in Q6H:
        for i, phase in enumerate(result["phases"][2:], 2):
            if sum(r["wall"] for r in q6h if r["i"] == i) > phase["operators"]["down"]["wall"]:
                raise ValueError("Q6H epochs exceed down window")
        result["q6h"] = q6h
    if fixture == OP6_FIXTURE or fixture in CROSS_LINKS:
        _check_op6(result, op6)
    if fixture == CROSS_FIXTURE:
        _check_cross(result, cross)
    elif fixture == CROSS_OFF_FIXTURE:
        _check_cross_off(result, cross)
    if fixture in DOWN_PREP:
        for row, phase in zip(down_rows, result["phases"][1:], strict=True):
            op = phase["operators"]["down"]
            if row["tq4"] + row["thalf"] > op["wall"] - op["reader"]:
                raise ValueError("preparation exceeds non-reader down time")
        result["down_prep"] = down_rows
    if fixture in FIRST_DOWN:
        _check_first_down(result, first["rows"])
        result["first_down"] = first["rows"]
    if fixture in GATE_PREP:
        for row, phase in zip(gate_rows, result["phases"][1:], strict=True):
            op = phase["operators"]["prepare"]
            if op["reader"] or row["ticks"] > op["wall"]:
                raise ValueError("gate preparation outside exclusive OP10 time")
        result["gate_prep"] = gate_rows
    if queue is not None:
        result["queue"] = queue
    return result


# tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
