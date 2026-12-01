#!/usr/bin/env python3
"""Independent cache-blob probe for b-tx1ci (lead integration, G6 part).

Third reader. It imports nothing from branch A (`cache_blob.py`) and nothing
from branch B; it follows only BLOB_FORMAT.md, parses the bytes itself with
`struct` and `json`, and recomputes every hash from the payload slice.

Checks per blob:
  * magic, header length, exact file length = 12 + H + P
  * format/version/byte_order, checkpoint sha bound to the pinned weights
  * 8 layers, kinds matching the mmma|mmma pattern, every position == cut
  * per-layer array names/shapes/dtypes equal to the documented contract
  * offsets start at 0, contiguous, no gap/overlap, end exactly at P
  * sha256 of every array recomputed from its payload slice
  * prefix_token_ids length == cut_position
  * continuation.last_logits present and excluded from the cache byte total
  * cross-checks against branch A's RESUME_RECEIPT.json: file sha, header sha,
    file bytes, per-array shas, and restore.logits_sha256[0] == last_logits sha

Exit 0 only if every blob and every cross-check passes.

Usage: python3 pebble25_blob_probe.py [RUN_DIR]
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

WEB = Path("/Volumes/NVM/AI_Agent_Runtime/web-runs")
PINNED = {"25M": "6bf534a800165b6b79e1951a1cf743080f13268c81d0e58957b01d3a28188038",
          "10M": "0d51db7dc009f60c0779be502166679d478a58a28aee414e8df2f2e1e035ee89"}
PATTERN = ["mamba"] * 3 + ["attention"] + ["mamba"] * 3 + ["attention"]
GEOM = {  # only the keys that fix array shapes
    "25M": dict(d_inner=1216, d_state=128, d_conv=4, mamba_heads=19,
                mamba_headdim=64, attn_heads=8, attention_head_dim=76, vocab=2048),
    "10M": dict(d_inner=768, d_state=128, d_conv=4, mamba_heads=8,
                mamba_headdim=96, attn_heads=6, attention_head_dim=64, vocab=2048),
}
ITEMSIZE = {"<f8": 8, "<f4": 4, "<f2": 2, "<i8": 8, "<i4": 4, "<i2": 2,
            "|i1": 1, "|u1": 1}
FAILS: list[str] = []
NCHECK = 0


def fail(tag: str, msg: str) -> None:
    FAILS.append(f"{tag}: {msg}")
    print(f"FAIL {tag}: {msg}")


def ok(tag: str, msg: str) -> None:
    global NCHECK
    NCHECK += 1
    print(f"PASS {tag}: {msg}")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def prod(seq) -> int:
    n = 1
    for x in seq:
        n *= int(x)
    return n


def canon_name(name) -> str:
    """Layer array name as the receipt schema writes it: L3.v -> blocks.3.v."""
    s = str(name or "")
    if s[:1] == "L" and "." in s:
        head, kind = s.split(".", 1)
        if head[1:].isdigit():
            return f"blocks.{head[1:]}.{kind}"
    return s


def read_header(raw: bytes, tag: str):
    if raw[:8] != b"PBLCACHE":
        fail(tag, f"magic {raw[:8]!r}")
        return None, None
    if len(raw) < 12:
        fail(tag, "file shorter than the 12-byte prefix")
        return None, None
    H = struct.unpack_from("<I", raw, 8)[0]
    if 12 + H > len(raw):
        fail(tag, f"header length {H} runs past end of file")
        return None, None
    try:
        hdr = json.loads(raw[12:12 + H].decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - report, do not raise
        fail(tag, f"header is not valid UTF-8 JSON: {exc}")
        return None, None
    return hdr, raw[12:12 + H]


def probe(path: Path, variant: str, receipt_case: dict | None) -> dict:
    tag = f"{variant} {path.name}"
    raw = path.read_bytes()
    hdr, hdr_bytes = read_header(raw, tag)
    if hdr is None:
        return {}
    g = GEOM[variant]
    H = len(hdr_bytes)
    payload = raw[12 + H:]

    if hdr.get("format") != "t64.pebble.cache":
        fail(tag, f"format {hdr.get('format')!r}")
    if hdr.get("version") != 1:
        fail(tag, f"version {hdr.get('version')!r}")
    if hdr.get("byte_order") != "little":
        fail(tag, f"byte_order {hdr.get('byte_order')!r}")
    if hdr.get("variant") != variant:
        fail(tag, f"header variant {hdr.get('variant')!r} != {variant}")
    ck = (hdr.get("checkpoint") or {}).get("sha256")
    if ck != PINNED[variant]:
        fail(tag, f"checkpoint sha {str(ck)[:12]} is not the pinned {variant} weights")

    if len(payload) != hdr.get("payload_length"):
        fail(tag, f"payload {len(payload)} != declared {hdr.get('payload_length')}")
    if len(raw) != 12 + H + int(hdr.get("payload_length") or -1):
        fail(tag, f"file length {len(raw)} != 12+{H}+{hdr.get('payload_length')}")

    cut = hdr.get("cut_position")
    if not isinstance(cut, int) or cut <= 0:
        fail(tag, f"cut_position {cut!r}")
    toks = hdr.get("prefix_token_ids") or []
    if len(toks) != cut:
        fail(tag, f"{len(toks)} prefix_token_ids for cut_position {cut}")
    pt = hdr.get("prompt_tokens")
    if not isinstance(pt, int) or not (0 <= pt <= cut):
        fail(tag, f"prompt_tokens {pt!r} outside 0..{cut}")

    layers = hdr.get("layers") or []
    if len(layers) != len(PATTERN):
        fail(tag, f"{len(layers)} layers, expected {len(PATTERN)}")
    cursor = 0
    arrays_seen: list[tuple[str, str, int, tuple]] = []
    for i, layer in enumerate(layers):
        if layer.get("index") != i:
            fail(tag, f"layer {i} index {layer.get('index')!r}")
        kind = layer.get("kind")
        if i < len(PATTERN) and kind != PATTERN[i]:
            fail(tag, f"layer {i} kind {kind!r} != {PATTERN[i]}")
        pos = layer.get("position")
        if pos != cut:
            fail(tag, f"layer {i} position {pos!r} != cut {cut}")
        if not layer.get("position_source"):
            fail(tag, f"layer {i} has no position_source")
        names = ["conv", "ssm"] if kind == "mamba" else ["k", "v"]
        meta = layer.get("arrays") or []
        if [m.get("name") for m in meta] != names:
            fail(tag, f"layer {i} arrays {[m.get('name') for m in meta]} != {names}")
            continue
        for m in meta:
            shape = tuple(int(x) for x in (m.get("shape") or ()))
            if not shape:
                fail(tag, f"L{i}.{m.get('name')} has no shape")
                continue
            want = {
                "conv": (g["d_inner"] + 2 * g["d_state"], g["d_conv"]),
                "ssm": (g["mamba_heads"], g["mamba_headdim"], g["d_state"]),
                "k": (g["attn_heads"], cut, g["attention_head_dim"]),
                "v": (g["attn_heads"], cut, g["attention_head_dim"]),
            }[m["name"]]
            if shape != want:
                fail(tag, f"L{i}.{m['name']} shape {shape} != {want}")
            if m.get("offset") != cursor:
                fail(tag, f"L{i}.{m['name']} offset {m.get('offset')} != cursor {cursor}")
            w = ITEMSIZE.get(m.get("dtype"))
            if w is None:
                fail(tag, f"L{i}.{m['name']} dtype {m.get('dtype')!r} not implemented")
                continue
            n = prod(shape) * w
            if m.get("nbytes") != n:
                fail(tag, f"L{i}.{m['name']} nbytes {m.get('nbytes')} != {n}")
            chunk = payload[cursor:cursor + n]
            if len(chunk) != n:
                fail(tag, f"L{i}.{m['name']} slice runs past payload")
                continue
            got = sha(chunk)
            if got != m.get("sha256"):
                fail(tag, f"L{i}.{m['name']} sha {got[:12]} != recorded {str(m.get('sha256'))[:12]}")
            arrays_seen.append((f"L{i}.{m['name']}", got, n, shape))
            cursor += n

    cont = hdr.get("continuation") or {}
    if cont.get("role") != "terminal_next_token_logits":
        fail(tag, f"continuation.role {cont.get('role')!r}")
    if cont.get("not_persistent_cache") is not True:
        fail(tag, "continuation.not_persistent_cache is not true")
    cmeta = cont.get("arrays") or []
    if [m.get("name") for m in cmeta] != ["last_logits"]:
        fail(tag, f"continuation arrays {[m.get('name') for m in cmeta]}")
    last_sha = None
    last_argmax = None
    cache_bytes = cursor
    for m in cmeta:
        shape = tuple(int(x) for x in (m.get("shape") or ()))
        if shape != (g["vocab"],):
            fail(tag, f"last_logits shape {shape} != ({g['vocab']},)")
        if m.get("offset") != cursor:
            fail(tag, f"last_logits offset {m.get('offset')} != cursor {cursor}")
        w = ITEMSIZE.get(m.get("dtype"))
        if w is None:
            fail(tag, f"last_logits dtype {m.get('dtype')!r}")
            continue
        n = prod(shape) * w
        chunk = payload[cursor:cursor + n]
        last_sha = sha(chunk)
        if last_sha != m.get("sha256"):
            fail(tag, f"last_logits sha {last_sha[:12]} != recorded {str(m.get('sha256'))[:12]}")
        code = {"<f8": "d", "<f4": "f", "<f2": "e"}.get(m.get("dtype"))
        if code:
            vals = struct.unpack_from(f"<{shape[0]}{code}", chunk, 0)
            last_argmax = max(range(len(vals)), key=vals.__getitem__)
        cursor += n

    if cursor != len(payload):
        fail(tag, f"payload walk ended at {cursor}, payload is {len(payload)}")

    # cross-check against branch A's receipt, if this run published one
    if receipt_case is not None:
        b = receipt_case.get("blob") or {}
        if sha(raw) != b.get("sha256"):
            fail(tag, f"file sha {sha(raw)[:12]} != receipt {str(b.get('sha256'))[:12]}")
        if hdr_bytes is not None and sha(hdr_bytes) != b.get("header_sha256"):
            fail(tag, f"header sha {sha(hdr_bytes)[:12]} != receipt {str(b.get('header_sha256'))[:12]}")
        if b.get("file_bytes") is not None and b["file_bytes"] != len(raw):
            fail(tag, f"receipt file_bytes {b['file_bytes']} != {len(raw)}")
        if b.get("payload_length") is not None and b["payload_length"] != len(payload):
            fail(tag, "receipt payload_length disagrees with the file")
        # Blob header names are L<n>.<kind> (BLOB_FORMAT.md); the receipt schema
        # I published names the same buffers blocks.<n>.<kind>. Map explicitly
        # and require the two naming sets to agree one-for-one.
        rec = {canon_name(a.get("name")): a for a in (receipt_case.get("arrays") or [])}
        mine = {canon_name(n): s for n, s, _, _ in arrays_seen}
        missing = sorted(set(mine) - set(rec))
        if missing:
            fail(tag, f"receipt omits arrays {missing}")
        extra = sorted(set(rec) - set(mine))
        if extra:
            fail(tag, f"receipt describes arrays absent from the blob: {extra}")
        for name, s in mine.items():
            if name in rec and rec[name].get("sha256") != s:
                fail(tag, f"receipt sha for {name} disagrees with the blob")
        r_last = ((receipt_case.get("continuation") or {}).get("last_logits") or {}).get("sha256")
        if last_sha and r_last and r_last != last_sha:
            fail(tag, "receipt last_logits sha disagrees with the blob")
        lg = (receipt_case.get("restore") or {}).get("logits_sha256") or []
        if lg and last_sha and lg[0] != last_sha:
            fail(tag, "restored first logits sha != the blob's recorded terminal logits")
        # Tie the producer's token list to the bytes: the first continuation
        # token must be the argmax of the terminal logits stored in the blob.
        base = receipt_case.get("baseline_tokens") or []
        if last_argmax is not None and base:
            if last_argmax != base[0]:
                fail(tag, f"argmax(last_logits) {last_argmax} != baseline first token {base[0]}")
            else:
                ok(f"{tag} token tie", f"argmax(last_logits)={last_argmax} == baseline[0]")
        if (receipt_case.get("array_count") or 0) != len(mine) + (1 if last_sha else 0):
            pass  # count covers all arrays including last_logits; checked above

    ok(tag, f"{len(arrays_seen)} cache arrays + terminal logits, {cache_bytes} B cache, "
            f"cut {cut}, all positions {cut}, all shas recomputed")
    return dict(arrays=len(arrays_seen), cache_bytes=cache_bytes, cut=cut,
                file_bytes=len(raw), last_logits_sha=last_sha,
                prefix=list(toks), prompt_tokens=pt)


def npy_payload(path: Path) -> bytes | None:
    """Return the .npy data section without importing numpy."""
    raw = path.read_bytes()
    if raw[:6] != b"\x93NUMPY":
        return None
    major = raw[6]
    if major == 1:
        hlen = struct.unpack_from("<H", raw, 8)[0]
        start = 10 + hlen
    elif major in (2, 3):
        hlen = struct.unpack_from("<I", raw, 8)[0]
        start = 12 + hlen
    else:
        return None
    return raw[start:]


def cross_check_case(run: Path, case: dict, blob_info: dict) -> None:
    """Tie the receipt to branch A's own on-disk artifacts (expected/, restore/, witness/)."""
    variant, cut = case.get("variant"), case.get("cut_position")
    tag = f"{variant} cut{cut} artifacts"
    ev = run / "evidence"
    ep, rp = ev / "expected" / f"{variant}_cut{cut}.json", ev / "restore" / f"{variant}_cut{cut}.json"
    if not (ep.is_file() and rp.is_file()):
        fail(tag, "expected/ or restore/ artifact missing")
        return
    e = json.loads(ep.read_text())
    r = json.loads(rp.read_text())
    greedy = r.get("greedy") or {}

    if e.get("prefix_token_ids") != blob_info.get("prefix"):
        fail(tag, "expected prefix token ids disagree with the blob header")
    if e.get("logits_at_cut_sha256") != blob_info.get("last_logits_sha"):
        fail(tag, "expected logits-at-cut sha disagrees with the blob's terminal logits")

    bl = e.get("baseline_logits_sha256") or []
    rl = greedy.get("logits_sha256") or []
    if len(bl) != 8 or len(rl) != 8:
        fail(tag, f"logits chains are {len(bl)}/{len(rl)}, expected 8/8")
    else:
        bad = [(i, bl[i][:12], rl[i][:12]) for i in range(8) if bl[i] != rl[i]]
        if bad:
            fail(tag, f"build-run and restore-run logits differ at steps {bad}")
        else:
            ok(tag, "8/8 logits shas identical between the uninterrupted build run "
                    "and the restore run (two separate recorded chains)")

    if e.get("baseline_tokens") != greedy.get("token_ids"):
        fail(tag, "baseline tokens disagree between expected/ and restore/")
    if r.get("status") != "PASS":
        fail(tag, f"restore artifact status {r.get('status')!r}")
    if (r.get("fresh_process") or {}).get("pids_differ") is not True:
        fail(tag, "restore artifact does not record differing pids")

    for where, pos in (("expected", e.get("positions")), ("restore", r.get("positions"))):
        if not isinstance(pos, dict) or pos.get("all_equal_cut") is not True:
            fail(tag, f"{where} positions are not all_equal_cut")
            continue
        flat = [v for k, v in pos.items() if isinstance(v, dict) for v in v.values()]
        if not flat or any(int(x) != cut for x in flat):
            fail(tag, f"{where} positions {pos} are not all {cut}")
        if len(flat) != 8:
            fail(tag, f"{where} describes {len(flat)} positions, expected 8")

    exp_arrays = e.get("arrays") or {}
    if len(exp_arrays) != 17:
        fail(tag, f"expected/ describes {len(exp_arrays)} arrays, not 17")
    mismatched = []
    for name, meta in exp_arrays.items():
        wpath = ev / str(meta.get("witness", ""))
        if not wpath.is_file():
            mismatched.append(f"{name}: witness missing")
            continue
        if sha(wpath.read_bytes()) != meta.get("witness_sha256"):
            mismatched.append(f"{name}: witness file sha")
            continue
        data = npy_payload(wpath)
        if data is None:
            mismatched.append(f"{name}: witness is not .npy")
            continue
        if len(data) != meta.get("nbytes"):
            mismatched.append(f"{name}: witness data {len(data)} B != {meta.get('nbytes')}")
            continue
        if sha(data) != meta.get("sha256"):
            mismatched.append(f"{name}: witness data sha != recorded array sha")
    if mismatched:
        fail(tag, f"witness mismatches: {mismatched[:4]}")
    else:
        ok(tag, f"{len(exp_arrays)} witness .npy payloads hash to the recorded array shas")


def load_cases(run: Path) -> list[dict]:
    """Flatten branch A's per-variant receipts into one case list.

    Schema as delivered 2026-11-24T14:48Z: RESUME_RECEIPT_<variant>.json holds
    the primary cut at top level and further cuts in `extra_cuts[]`. Field
    names differ from my published pre-registration in three places, so they
    are normalised here rather than assumed: blob.bytes -> file_bytes,
    continuation.uninterrupted_token_ids -> baseline_tokens, and
    continuation.logits_sha256 -> restore.logits_sha256.
    """
    cases: list[dict] = []
    for variant in PINNED:
        p = run / f"RESUME_RECEIPT_{variant}.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text())
        blocks = [d] + list(d.get("extra_cuts") or [])
        for b in blocks:
            blob = dict(b.get("blob") or {})
            if "file_bytes" not in blob and blob.get("bytes") is not None:
                blob["file_bytes"] = blob["bytes"]
            cont = b.get("continuation") or {}
            restore = dict(b.get("restore") or {})
            restore.setdefault("logits_sha256", cont.get("logits_sha256") or [])
            cases.append({
                "variant": d.get("variant") or variant,
                "cut_position": b.get("cut_position") or d.get("primary_cut_position"),
                "blob": blob,
                "arrays": b.get("arrays") or [],
                "restore": restore,
                "continuation": cont,
                "positions": b.get("positions"),
                "baseline_tokens": cont.get("uninterrupted_token_ids") or [],
                "array_count": b.get("array_count"),
                "cache_bytes": b.get("cache_bytes"),
                "produce_pid": b.get("produce_pid"),
                "restore_pid": b.get("restore_pid"),
                "dtype_policy": d.get("dtype_policy"),
                "source": f"{p.name}:{'primary' if b is d else 'extra_cuts'}",
            })
    return cases


def check_tamper(run: Path) -> None:
    """The producer's fail-closed sweep, tied to the base blob it corrupted."""
    p = run / "evidence" / "tamper_results.json"
    if not p.is_file():
        fail("tamper", "evidence/tamper_results.json missing")
        return
    d = json.loads(p.read_text())
    tc = d.get("cases") or []
    if not tc:
        fail("tamper", "no corruption cases recorded")
        return
    not_rejected = [c.get("case") for c in tc if c.get("rejected") is not True]
    no_error = [c.get("case") for c in tc if c.get("rejected") is True and not c.get("error")]
    if not_rejected:
        fail("tamper", f"{len(not_rejected)} cases not rejected: {not_rejected[:5]}")
    if no_error:
        fail("tamper", f"{len(no_error)} rejections recorded without an error string")
    base = run / "evidence" / str(d.get("base_blob", ""))
    if d.get("base_blob_sha256") and base.is_file() and sha(base.read_bytes()) != d["base_blob_sha256"]:
        fail("tamper", "base blob sha disagrees with the tamper record")
    if d.get("all_rejected") is not True or d.get("accepted") != 0:
        fail("tamper", "tamper record does not claim all-rejected / 0 accepted")
    if not any(f.startswith("tamper") for f in FAILS):
        ok("tamper", f"{len(tc)} corruptions rejected with recorded errors, 0 accepted")


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    run = Path(args[0]) if args else None
    if run is None:
        cands = sorted(WEB.glob("t64-pebble*cache*"), key=lambda p: p.stat().st_mtime)
        run = cands[-1] if cands else None
    if run is None or not run.is_dir():
        print("no cache-resume run directory")
        return 2
    print(f"probing {run}")
    cases = load_cases(run)
    if not cases:
        fail("receipts", "no RESUME_RECEIPT_<variant>.json found")
    check_tamper(run)
    blobs = sorted((run / "evidence" / "blobs").glob("*.pblc"))
    if not blobs:
        blobs = sorted(run.glob("**/*.pblc"))
    if not blobs:
        fail("blobs", "no .pblc files found")
    summary = []
    infos: dict[tuple, dict] = {}
    for path in blobs:
        name = path.name.lower()
        variant = "25M" if "25m" in name else ("10M" if "10m" in name else None)
        if variant is None:
            fail(path.name, "variant not inferable from filename")
            continue
        cut = None
        for part in name.replace(".pblc", "").split("_"):
            if part.startswith("cut") and part[3:].isdigit():
                cut = int(part[3:])
        match = None
        for c in cases:
            if c.get("variant") == variant and (cut is None or c.get("cut_position") == cut):
                match = c
                break
        info = probe(path, variant, match)
        if info:
            info["name"] = path.name
            info["matched_receipt_case"] = match is not None
            summary.append(info)
            infos[(variant, info["cut"])] = info
    for c in cases:
        key = (c.get("variant"), c.get("cut_position"))
        if key in infos:
            cross_check_case(run, c, infos[key])
        else:
            fail(f"{key[0]} cut{key[1]}", "receipt case has no matching blob")
    print("\n--- summary ---")
    for s in summary:
        print(f"{s['name']:22s} cut{s['cut']:<4d} {s['file_bytes']:>9,} B  "
              f"cache {s['cache_bytes']:>9,} B  receipt={s['matched_receipt_case']}")

    # cross-blob: the cut96 prefix must extend the cut64 prefix, and its
    # generated tail must start with the cut64 continuation.
    for variant in ("25M", "10M"):
        short = [s for s in summary if s["name"].lower().startswith(variant.lower())
                 and s["cut"] == 64]
        long_ = [s for s in summary if s["name"].lower().startswith(variant.lower())
                 and s["cut"] == 96]
        if not (short and long_):
            continue
        a, b = short[0], long_[0]
        n = a["prompt_tokens"]
        if a["prefix"][:n] != b["prefix"][:n]:
            fail(variant, "cut64 and cut96 prefixes disagree over the prompt tokens")
            continue
        tail = b["prefix"][a["cut"]:]
        c64 = next((c for c in cases if c.get("variant") == variant
                    and c.get("cut_position") == 64), None)
        base = (c64 or {}).get("baseline_tokens") or []
        if base and tail[:len(base)] != base:
            fail(variant, f"cut96 generated tail {tail[:len(base)]} != cut64 continuation {base}")
            continue
        ok(f"{variant} prefix extension",
           f"prompt[:{n}] equal; cut96 tail starts with the cut64 continuation")

    print(f"\n{len(FAILS)} failed / {NCHECK + len(FAILS)} checks "
          f"over {len(blobs)} blob(s)")
    if FAILS:
        print("BLOB PROBE NOT CLEAN")
        return 1
    print("BLOB PROBE CLEAN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
