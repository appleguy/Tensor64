"""R1 F128 boot linker for the two-bank V10 schedule and V11 correction.

The input is the index from an independently verified native image. This is
an address proof, not a binary verifier or an allocation by the guest linker.
Cart offsets are relative to the start of the payload. RDRAM addresses are
physical. PI descriptors are (source, destination, bytes). The independent
512 MiB Engram payload and executable are not copied in this plan.
"""
import argparse
import hashlib
import json
from pathlib import Path

from trainer_core.l1.architecture import R1Architecture
from trainer_core.l1.image import (HEADER, EXPONENT_OFFSET, PATCH_START, PATCH_SIZE,
                                   TILE, ENGRAM, check_address_map)
from . import l1_refine as r

NATIVE = ("r1-luv-v2", "r1-luv-v3")
ROUTER = "router_norms_taps"
EXPERT = "routed"
STREAM = "stream"
VOLATILE = {"runtime_ui", "scratch", "kv", "bank0", "bank1"}


def placement(name, entry):
    """Keep all of stem 0, coda K/V and gate/up, and the shared projections."""
    if name == ENGRAM:
        return "sd"
    if entry["kind"] != "w4":
        return "post_gain" if name == "reread_gain" else ROUTER
    if entry["planes"] == 29:
        return EXPERT
    block, *fields = name.split(".")
    if block == "dense":
        if fields[0] == "2":
            return STREAM if fields[2] in ("down", "q", "o") else "coda"
        return "stems" if fields[0] == "0" else STREAM
    if block == "core":
        return "adapters" if "adapters" in fields else "core"
    return {"wide": "refine", "embedding": "head", "engram": "engram"}[block]


def _geometry(index):
    cfg = index["header"]["config"]
    R1Architecture().check_config(cfg)
    if index["schema"] not in NATIVE or index["program_reserve"] != 2**21:
        raise ValueError("expected native F128 with 2 MiB program reserve")
    exps = [x for row in index["header"]["tensors"] for x in row.get("exponents", ())]
    check_address_map(index, exps)
    if len(exps) != 502 or EXPONENT_OFFSET + len(exps) > PATCH_START:
        raise ValueError("exponent directory")
    patch = index.get("down_patch")
    if index["schema"] == NATIVE[0]:
        if patch is not None:
            raise ValueError("unexpected v2 patch")
    elif (not patch or patch["name"] != "core.2.down" or patch["expert"] != 13
          or patch["columns"] != [44, 87] or patch["offset"] != PATCH_START
          or patch["size"] != PATCH_SIZE or PATCH_START + PATCH_SIZE > HEADER):
        raise ValueError("unexpected v3 patch")
    return patch


def _coalesce(slices, limit):
    # Combine only if BOTH sides are contiguous. No transfer touches KV, the
    # banks, runtime memory or address alignment gaps. Split at the cold-price cap.
    out = []
    for src, dst, size in slices:
        if (src | dst | size) & 7 or size <= 0:
            raise ValueError("PI alignment")
        while size:
            if not out or (out[-1][0]+out[-1][2], out[-1][1]+out[-1][2]) != (src, dst) or out[-1][2] == limit:
                out.append([src, dst, 0])
            n = min(limit - out[-1][2], size)
            out[-1][2] += n
            src, dst, size = src+n, dst+n, size-n
    return out


def link(index, *, limit=262144):
    """Map the optional patch by aliasing the cold-loaded, immutable header."""
    if type(limit) is not int or limit <= 0 or limit % 16 or limit > 262144:
        raise ValueError("invalid PI cap")
    patch = _geometry(index)
    sim = r.Live(r.C.defaults(), split=True, arithmetic="exact", qkv="exact", order="under_up")
    m = sim.mem
    spans = m["spans"]
    cursors = {k: a for k, (a, b) in spans.items() if k not in VOLATILE}
    tensors, slices = {}, []
    pos = 0
    streamed = routed = 0

    def map_range(name, target, start, size):
        nonlocal pos, streamed, routed
        if pos != start:
            raise ValueError(f"missing or overlapping cart extent at {name}")
        pos += size
        item = dict(cart=start, size=size, target=target)
        if target == STREAM:
            streamed += size
        elif target == EXPERT:
            routed += size
        else:
            dst = cursors[target]
            cursors[target] += size
            if cursors[target] > spans[target][1]:
                raise ValueError(f"{name} overruns {target}")
            slices.append((start, dst, size))
            item["rdram"] = dst
        tensors[name] = item

    map_range("header", ROUTER, 0, HEADER)
    extents = []
    for name, t in index["tensors"].items():
        target = placement(name, t)
        if target == "sd":
            continue
        if t["kind"] == "w4":
            start = t["parts"][0][3]
            n = sum(row[-1] for row in t["parts"])
            if n != t["nbytes"] - t["planes"] or n % TILE:
                raise ValueError("bad stripe count")
        else:
            start, n = t["physical"], (t["nbytes"] + 15) & ~15
        extents.append((start, name, target, n))
    for start, name, target, n in sorted(extents):
        map_range(name, target, start, n)
    if pos != index["cartridge_payload"]:
        raise ValueError("cart end")
    map_range("guard", "expert_guard", m["guard_cart_start"], sim.plan.length)
    if (pos != m["model_rom"] or routed != m["expert_bytes"]
            or any(v != spans[k][1] for k, v in cursors.items())):
        raise ValueError("memory ledger mismatch")
    commands = _coalesce(slices, limit)
    cold = sum(cmd[2] for cmd in commands)
    if cold != m["cold_payload"] or cold + streamed + routed != pos:
        raise ValueError("unaccounted cart bytes")
    header = tensors["header"]["rdram"]
    alias = None if not patch else dict(rdram=header+PATCH_START, size=PATCH_SIZE,
                                        pairs=header+PATCH_START+16, sha256=patch["sha256"])
    plan = r.T.PROFILES[r.T.DEFAULT]
    return dict(schema="t64.boot.f128.1", evidence="ANALYTIC", native=index["schema"],
                cart_sha256=index["cart_sha256"], engram_sha256=index["engram_sha256"],
                memory=m, transfers=commands, tensors=tensors, correction=alias,
                cold_bytes=cold, cold_commands=len(commands), profile=r.T.DEFAULT,
                cold_pi_ms=sum(plan.service(n) for _, _, n in commands) / r.T.MS,
                per_token_fixed=streamed, per_token_expert=routed//29*2*3,
                per_token_total=streamed+routed//29*2*3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    raw = a.index.read_bytes()
    if hashlib.sha256(raw).hexdigest() != a.sha256:
        raise ValueError("unexpected index")
    result = link(json.loads(raw))
    result["index_sha256"] = a.sha256
    a.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
