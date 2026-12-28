"""Read V6 Think GGUFs in place on Flux. Account for tied outputs, not just file size.

The launcher streams this module to the existing gguf-py installation. It never
loads a model into an inference server or emits a repacked checkpoint. Run from
the repo with python3 -B -m codesign.event_sim.v6_weight_layout.
"""
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import subprocess
import sys

REVISION = "97075ade5107b384c1587ae6365dc40ecb754d72"
BASE = Path("/mnt/d/t64")
SNAP = BASE / "hf/hub/models--nkthebass--tinybrainbot-360m-a75m-v6-think/snapshots" / REVISION
STEM = "tinybrainbot-360m-a75m-v6-think-"
DERIVED = BASE / "v6-weight-c128-20261227"
BLOBS = {
    "Q8_0": "de98dd608aa353f24a2811cb0b543602713f177471e5509c9c46dd84cebddcca",
    "Q4_K_M": "10077c9f1f4789994420912a97f6e219a57cf0d0f377828c8e50dee146429675",
    "F16": "560fefef1957b50e65232a82e7d275c84137bfe0904d6952bfd5a303689c4954",
}
FILES = {**{k: SNAP / (STEM + k + ".gguf") for k in BLOBS},
         **{k: DERIVED / (k + ".gguf") for k in ("Q5_K_M", "Q6_K")}}
EXPERTS = {"ffn_gate_exps", "ffn_down_exps", "ffn_up_exps"}
ATTN = {"attn_q", "attn_k", "attn_v", "attn_output"}
TABLE = "token_embd"
ROUTER = "ffn_gate_inp"
TYPES = {"Q8_0": (32, 34), "Q4_K": (256, 144), "Q5_K": (256, 176),
         "Q6_K": (256, 210), "F16": (1, 2), "F32": (1, 4)}
PAGE, SECTOR, BAND = 131072, 512, 128
MIXES = {
    "V8": ("Q8_0", {"attn_v"}), "O8": ("Q8_0", {"attn_output"}),
    "KV8": ("Q8_0", {"attn_k", "attn_v"}),
    "QVO8": ("Q8_0", ATTN-{"attn_k"}), "KVO8": ("Q8_0", ATTN-{"attn_q"}),
    "V16": ("F16", {"attn_v"}), "VO16": ("F16", {"attn_v", "attn_output"}),
    "VO6": ("Q6_K", {"attn_v", "attn_output"}), "Att6": ("Q6_K", ATTN),
    "QK8": ("Q8_0", {"attn_q", "attn_k"}), "VO8": ("Q8_0", {"attn_v", "attn_output"}),
    "Att8": ("Q8_0", ATTN), "Att16": ("F16", ATTN),
    "Table8": ("Q8_0", {TABLE}), "Table16": ("F16", {TABLE}),
    "Gate8": ("Q8_0", {"ffn_gate_exps"}), "Up8": ("Q8_0", {"ffn_up_exps"}),
    "Down8": ("Q8_0", {"ffn_down_exps"}), "Dense8": ("Q8_0", ATTN | {TABLE}),
    "Ends8": ("Q8_0", EXPERTS), "Ends16": ("F16", EXPERTS),
    "Experts8": ("Q8_0", EXPERTS), "Experts5": ("Q5_K_M", EXPERTS),
    "Experts6": ("Q6_K", EXPERTS), "Dense6": ("Q6_K", ATTN | {TABLE}),
    "GateUp8": ("Q8_0", {"ffn_gate_exps", "ffn_up_exps"}),
}


def ceil_bytes(n, align):
    return (n + align - 1) // align * align


def tensor_row(t):
    name = t.name
    family = name.split(".")[-2]
    layer = int(name.split(".")[1]) if name.startswith("blk.") else None
    shape = list(map(int, t.shape))
    dims = shape[:]
    while len(dims) > 1 and dims[-1] == 1:
        dims.pop()
    fmt = t.tensor_type.name
    group, size = TYPES[fmt]
    n, at = int(t.n_bytes), int(t.data_offset)
    if dims[0] % group or n * group != math.prod(dims)*size:
        raise ValueError(f"nonintegral packed row {name}")
    row = (dims[0]//group)*size
    count = 24 if family in EXPERTS else 1
    if (count == 24 and dims[-1] != count) or n % count:
        raise ValueError(name)
    per = n//count
    return dict(family=family, layer=layer, type=fmt, dimensions=dims,
                directory_rank=len(shape), file_offset=at, block_elements=group,
                block_bytes=size, row_bytes=row, matrix_bytes=per, file_bytes=n,
                active_bytes=per*(4 if count == 24 else 1),
                first_sector_offset=at % SECTOR,
                one_matrix_sectors=ceil_bytes(at % SECTOR + per, SECTOR)//SECTOR)


def summarize(tensors):
    families = defaultdict(Counter)
    types = defaultdict(Counter)
    loaded = Counter()
    bundle = [0]*12
    expert_cmd = [0]*12
    sector_pad = 0
    active_blocks = Counter()
    for t in tensors.values():
        f, fmt = t["family"], t["type"]
        families[f].update({"stored": t["file_bytes"], "active": t["active_bytes"]})
        types[f][fmt] += 1
        loaded[fmt] += t["active_bytes"]
        active_blocks[fmt] += t["active_bytes"] // t["block_bytes"]
        # Independent extents include leading and trailing partial sectors.
        # Every matrix is a multiple of 512 bytes on these five checkpoints.
        n = t["matrix_bytes"]
        if n % SECTOR:
            raise ValueError("matrix is not a whole number of sectors")
        fetched = t["one_matrix_sectors"] * SECTOR
        sector_pad += (fetched - n) * (4 if f in EXPERTS else 1)
        if f in EXPERTS:
            bundle[t["layer"]] += t["matrix_bytes"]
            expert_cmd[t["layer"]] += ceil_bytes(fetched, PAGE) // PAGE
    if not all(bundle) or any(n % SECTOR for n in bundle):
        raise ValueError("unresolved bundle rounding")
    table = families[TABLE]["active"]
    head_row = table//32000
    attention = sum(families[k]["active"] for k in ATTN)
    experts = sum(bundle)*4
    total = sum(loaded.values())
    pi = table+attention+experts
    const = total-pi
    if const != 25*3072 + 12*73728 or head_row*32000 != table:
        raise ValueError("unexpected routing, normalization or tied table")
    return {
        "stored": sum(f["stored"] for f in families.values()), "active_blocks": active_blocks,
        "active_independent_sector_slack": sector_pad,
        "active": total, "active_by_type": loaded, "families": dict(families),
        "types": dict(types), "head": table, "embedding_row": head_row,
        "band128": head_row*BAND, "head_sector_period": SECTOR//math.gcd(head_row*BAND, SECTOR),
        "expert": experts, "attention": attention, "fp32": const,
        "pi_projections": pi, "pi8": pi+8*head_row, "one_embedding_plus_active": total+head_row,
        "bundle_bytes": bundle, "bundle_sectors": [n//SECTOR for n in bundle],
        "expert_separate_jobs": expert_cmd,
        "expert_packed_jobs": [ceil_bytes(n, PAGE)//PAGE for n in bundle],
        "bundles_24_per_layer_page_slack": sum(ceil_bytes(n, PAGE)-n for n in bundle)*24,
        "warm30": 30*head_row*BAND, "warm6": 6*head_row*BAND,
        "pi8_warm36": pi+8*head_row-36*head_row*BAND,
    }


def make_mix(files, label):
    source, families = MIXES[label]
    base = files["Q4_K_M"]
    other = files[source]
    changed = [key for key, row in base.items() if row["family"] in families and
               (not label.startswith("Ends") or row["layer"] in (0, 11)) and
               row["type"] != other[key]["type"]]
    assembled = dict(base)
    assembled.update({k: other[k] for k in changed})
    return dict(source=source, changed=changed, **summarize(assembled))


def same_bytes(a, b):
    # The derived GGUFs explicitly serialize trailing singleton dimensions.
    import numpy as np
    return np.array_equal(a.data.view(np.uint8).ravel(), b.data.view(np.uint8).ravel())


def audit():
    import gguf
    readers = {k: gguf.GGUFReader(str(p), "r") for k, p in FILES.items()}
    files, actual = {}, {}
    for k, r in readers.items():
        p = FILES[k]
        # A snapshot can resolve through a second, content-store symlink.
        digest = subprocess.check_output(["zhash", str(p.resolve(strict=True))], text=True).split()[0]
        if k in BLOBS and digest != BLOBS[k]:
            raise ValueError(f"unexpected model revision {p}")
        raw = {t.name: t for t in r.tensors}
        rows = {name: tensor_row(t) for name, t in raw.items()}
        if len(rows) != 122 or len(raw) != len(r.tensors) or "output.weight" in raw:
            raise ValueError("expected tied V6 topology")
        cursor = int(r.data_offset)
        for row in sorted(rows.values(), key=lambda t: t["file_offset"]):
            if row["file_offset"] != cursor:
                raise ValueError("unexpected inter-tensor padding")
            cursor += row["file_bytes"]
        if p.stat().st_size != cursor:
            raise ValueError("file extent mismatch")
        actual[k] = raw
        files[k] = dict(path=str(p), file_bytes=cursor, origin="publisher" if k in BLOBS else "derived",
                        tensor_start=int(r.data_offset), alignment=int(r.alignment),
                        zhash=digest,
                        tensors=rows, **summarize(rows))
    pairs = {}
    for a, b in combinations(files, 2):
        x, y = files[a]["tensors"], files[b]["tensors"]
        if x.keys() != y.keys() or any(x[n]["dimensions"] != y[n]["dimensions"] for n in x):
            raise ValueError(f"tensor geometry changed between {a} and {b}")
        identity = [n for n in x if x[n]["type"] == y[n]["type"]
                    and same_bytes(actual[a][n], actual[b][n])]
        pairs[a+"/"+b] = dict(identical=identity, count=len(identity),
                              identical_bytes=sum(x[n]["file_bytes"] for n in identity),
                              changed_type=[n for n in x if x[n]["type"] != y[n]["type"]],
                              changed_payload_same_type=[n for n in x if n not in identity and
                                                         x[n]["type"] == y[n]["type"]])
    mixes = {name: make_mix({k:v["tensors"] for k,v in files.items()}, name) for name in MIXES}
    return dict(revision=REVISION, gguf_reader=subprocess.check_output(
        ["git", "-C", str(Path.home()/"llama.cpp"), "rev-parse", "HEAD"], text=True).strip(),
        files=files, pairs=pairs, mixes=mixes,
        units="Bytes unless labeled. Active counts one full table and four experts per layer. "
              "pi8 excludes FP32 constants and adds an eight-row embedding. No physical timing.")


def verify(data, sweeps):
    """Match layout arithmetic against tensors actually swapped by the PC runner."""
    labels = dict(Q4="Q4_K_M", Q5="Q5_K_M", Q6="Q6_K", Q8="Q8_0", F16="F16")
    files = data["files"]
    pairs = data["pairs"]
    seen = set()
    for sweep in sweeps:
        if (sweep["revision"] != data["revision"] or sweep["cap"] != 128 or
                sweep["cache"] != "f16/f16" or sweep["llama"] != data["gguf_reader"]):
            raise ValueError("different sweep basis")
        for short, key in labels.items():
            if files[key]["zhash"] != sweep["hashes"][short]:
                raise ValueError("different source: "+key)
        for name, arm in sweep["layouts"].items():
            row = data["mixes"][name]
            if (arm["active_bytes"] != row["active"] or set(arm["swaps"]) != set(row["changed"])
                    or arm["bytes"] != row["stored"]+files["Q4_K_M"]["tensor_start"]):
                raise ValueError("mixed arm mismatch: "+name)
            seen.add(name)
    if any(p["changed_payload_same_type"] for p in pairs.values()):
        raise ValueError("same encoding, different bytes")
    if any(p["count"] != (37 if "F16" in k or "Q8_0" in k else 50) for k,p in pairs.items()):
        raise ValueError("tensor overlap changed")
    metrics = {"matched_hybrids": len(seen), "pair_comparisons": len(pairs)}
    for name, row in (files | data["mixes"]).items():
        if row["active"] != row["pi_projections"] + row["fp32"]:
            raise ValueError("incomplete weight ledger")
        for field in ("active", "pi8", "head", "attention", "expert", "pi8_warm36"):
            metrics[name+"."+field] = row[field]
    return metrics


if __name__ == "__main__":
    if sys.argv[1:] == ["--flux"]:
        print(json.dumps(audit(), indent=2))
    elif len(sys.argv) >= 4 and sys.argv[1] == "--verify":
        layout, *sweeps = [json.loads(Path(p).read_bytes()) for p in sys.argv[2:]]
        print(json.dumps(verify(layout, sweeps), indent=2))
    elif not sys.argv[1:]:
        subprocess.run(["fleet-ssh", "-C", str(BASE), "flux",
                        "PYTHONPATH=$HOME/llama.cpp/gguf-py ~/t64/venv-train-3070/bin/python -B - --flux"],
                       input=Path(__file__).read_bytes(), check=True)
    else:
        raise SystemExit("run without arguments from the Studio checkout")
