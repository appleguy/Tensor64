"""Read-only T64INV receipt. Sector maps describe allocation, not GGUF contents."""
from collections import deque
import re
from urllib.parse import unquote_to_bytes


BUILD = "f8fc23e7"
PATHS_BUILD = "1513a2dc"
DIRECTORIES = ("/", "/T64", "/Tensor64", "/t64n1", "/TinyBrain", "/Haidass")
TARGET = 239386336
MODEL_SIZES = (TARGET, 408867040, 238510816)
SECTOR = 512
MAX_FILES = 32
MAX_EXTENTS = 64
PREFIX = "T64INV,"
TERMINALS = tuple(
    f"T64INV,END,list=0,files={n},maps=0,free_rc=0,unmount=0,release=0,denied=0,ok=1"
    for n in range(MAX_FILES + 1)
)


def _read(rows, tag, keys):
    parts = rows.popleft().split(",") if rows else []
    if parts[:2] != ["T64INV", tag] or len(parts) != 2 + len(keys.split()):
        raise ValueError(f"missing or malformed T64INV {tag}")
    result = {}
    for field, key in zip(parts[2:], keys.split()):
        name, _, value = field.partition("=")
        if name != key or not value:
            raise ValueError(f"expected {tag}.{key}")
        if key in ("build", "name", "text"):
            result[key] = value
        elif (re.fullmatch(r"0|[1-9][0-9]{0,19}", value)
              and int(value) < 1 << (64 if key == "bytes" else 32)):
            result[key] = int(value)
        else:
            raise ValueError(f"invalid unsigned {tag}.{key}")
    return result


def _name(rows, entry, paths):
    chunks = [entry["name"]]
    while rows and rows[0].startswith("T64INV,NAME,"):
        row = _read(rows, "NAME", "id part text")
        if row["id"] != entry["id"] or row["part"] != len(chunks):
            raise ValueError("out-of-order filename continuation")
        chunks.append(row["text"])
    for chunk in chunks:
        if len(chunk) > 96 or not re.fullmatch(r"(?:[A-Za-z0-9._-]|%[0-9A-F]{2})+", chunk):
            raise ValueError("bad filename escape or chunk length")
    encoded = "".join(chunks)
    raw = unquote_to_bytes(encoded)
    stem, _, extension = raw.rpartition(b".")
    named = bool(stem) and extension.lower() in (b"gguf", b"ggu")
    if (not raw or raw in (b".", b"..") or len(raw) > 255
            or not (named or (paths and entry["bytes"] in MODEL_SIZES))
            or any(c < 32 or c in b"/\\" for c in raw)):
        raise ValueError("expected a /T64 model basename")
    # FF_LFN_UNICODE=2. A .GGU short name may hide a .GGUF long name.
    kind = ("gguf" if extension.lower() == b"gguf" else "ggu_candidate") if named else "size_match"
    entry.update(name=raw.decode("utf-8"), name_encoded=encoded, name_kind=kind)


def _span(fs, lba, sectors):
    """Return the half-open allocation in clusters, including partial final clusters."""
    first, offset = divmod(lba - fs["heap"], fs["spc"])
    limit = first + (sectors + fs["spc"] - 1) // fs["spc"]
    if offset or first < 0 or not sectors or limit > fs["clusters"]:
        raise ValueError("unaligned or out-of-volume T64INV extent")
    return first, limit


def _file(rows, index, fs, spans, paths):
    entry = _read(rows, "FILE", "id name bytes")
    if entry["id"] != index or index >= MAX_FILES:
        raise ValueError("unexpected T64INV file index")
    _name(rows, entry, paths)
    extents = []
    while rows and rows[0].startswith("T64INV,EXT,"):
        e = _read(rows, "EXT", "id i lba sectors")
        if e["id"] != index or e["i"] != len(extents) or len(extents) >= MAX_EXTENTS:
            raise ValueError("unexpected T64INV extent index")
        if extents:
            prev = extents[-1]
            if prev["sectors"] % fs["spc"] or prev["lba"] + prev["sectors"] == e["lba"]:
                raise ValueError("partial interior or unmerged adjacent extent")
        spans.append(_span(fs, e["lba"], e["sectors"]))
        extents.append(e)
    summary = _read(rows, "MAP", "id rc extents base contig")
    base = extents[0]["lba"] if extents else 0
    rc = summary["rc"]
    if (rc > 4 or (rc and extents)
            or summary != dict(id=index, rc=rc, extents=len(extents), base=base, contig=int(len(extents) == 1))):
        raise ValueError("wrong T64INV file map")
    sectors = (entry["bytes"] + SECTOR - 1) // SECTOR
    if not rc and (sum(e["sectors"] for e in extents) != sectors or sectors > 4194304 * fs["spc"]):
        raise ValueError("file map does not cover exactly the reported file sectors")
    entry.update(extents=extents, map=summary)
    return entry


def verify(lines, *, rejected=False, paths=False):
    """A failed inventory can identify a dismounted, released guest for idle only."""
    rows = deque(lines)
    begin = _read(rows, "BEGIN", "build target")
    if begin != dict(build=PATHS_BUILD if paths else BUILD, target=TARGET):
        raise ValueError("wrong T64INV build or target")
    fs = _read(rows, "FS", "rc type spc sector clusters vol heap")
    spc = fs["spc"]
    if fs["rc"] > 19 or fs["sector"] != SECTOR or fs["type"] > 4:
        raise ValueError("invalid T64INV filesystem")
    supported = ((fs["type"] == 3 and 65525 <= fs["clusters"] <= 0x0fffffee and spc <= 128)
                 or (fs["type"] == 4 and 0 < fs["clusters"] <= 0xfffffff5 and spc <= 65536))
    geometry = (not fs["rc"] and supported and spc and not spc & (spc - 1)
                and fs["heap"] > fs["vol"] and fs["heap"] + fs["clusters"] * spc <= 1 << 32)
    files, spans, directories = [], [], []
    for i, path in enumerate(DIRECTORIES if paths else ("/T64",)):
        if fs["rc"]:
            break
        first = len(files)
        while rows and rows[0].startswith("T64INV,FILE,"):
            if not spc:
                raise ValueError("file list without a mounted volume")
            entry = _file(rows, len(files), fs, spans, paths)
            if paths:
                if not i and not entry["name"].lower().startswith(
                        ("tb360", "tinybrain", "t64", "tensor64", "haidass")):
                    raise ValueError("unexpected root candidate")
                entry["path"] = path.rstrip("/") + "/" + entry["name"]
            files.append(entry)
        if paths:
            record = _read(rows, "DIR", "id present first count rc")
            if (record["id"] != i or record["first"] != first or record["count"] != len(files)-first
                    or record["rc"] > 19 or record["present"] > 1
                    or (not record["present"] and (record["count"] or (not i and not record["rc"])))):
                raise ValueError("inconsistent project directory listing")
            directories.append(dict(record, path=path))
            if record["rc"]:
                break
    free = _read(rows, "FREE", "rc free max lba need fits")
    terminal = rows[0] if rows else None
    end = _read(rows, "END", "list files maps free_rc unmount release denied ok")
    if paths and not fs["rc"] and end["list"] != directories[-1]["rc"]:
        raise ValueError("directory failure hidden in terminal")
    failed = sum(f["map"]["rc"] != 0 for f in files)
    ok = int(not (fs["rc"] or end["list"] or failed or free["rc"]))
    if (rows or end["list"] > 19 or free["rc"] > 4 or end != dict(
            list=end["list"], files=len(files), maps=failed, free_rc=free["rc"],
            unmount=0, release=0, denied=0, ok=ok)):
        raise ValueError("missing T64INV results or unclean SD handback")
    if not geometry and (not free["rc"] or failed != len(files)):
        raise ValueError("successful allocation scan without valid geometry")
    cluster_bytes = spc * SECTOR
    need = (TARGET + cluster_bytes - 1) // cluster_bytes if cluster_bytes else 0
    allocated = sum(stop - start for start, stop in spans)
    if free["rc"]:
        if free["need"] not in (0, need) or any(free[k] for k in ("free", "max", "lba", "fits")):
            raise ValueError("failed scan claimed free space")
    elif (free["need"] != need or free["fits"] != int(free["max"] >= need)
          or not free["max"] <= free["free"] <= fs["clusters"] - allocated
          or bool(free["free"]) != bool(free["max"]) or bool(free["lba"]) != bool(free["max"])):
        raise ValueError("invalid free-space scan")
    if free["max"]:
        spans.append(_span(fs, free["lba"], free["max"] * spc))
    spans.sort()
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError("overlapping file allocations or reported free run")
    if rejected:
        if ok:
            raise ValueError("expected a rejected T64INV inventory")
        return dict(terminal=terminal, end=end, inventory_usable=False, timing_usable=False)
    if not ok or terminal != TERMINALS[len(files)]:
        raise ValueError("failed or incomplete T64INV inventory")
    free.update(free_bytes=free["free"] * cluster_bytes, max_bytes=free["max"] * cluster_bytes)
    exact = sum(f["name_kind"] == "gguf" for f in files)
    possible = any(f["name_kind"] == "size_match" for f in files)
    listing = "gguf" if exact else "size_candidate" if possible else "alias_only" if files else "empty"
    return dict(begin=begin, fs=fs, files=files, free=free, end=end, terminal=terminal,
                **({"directories": directories} if paths else {}),
                listing=listing, names_complete=exact == len(files),
                inventory_usable=True, timing_usable=False)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.289
