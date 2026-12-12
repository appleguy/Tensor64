"""Synthetic native index, no weights, private captures or device required."""
from math import prod

import pytest

from . import l1_boot as boot


def _matrices():
    def attention(name):
        for key, rows in zip("qkvo", (512, 256, 256, 512)):
            yield f"{name}.attention.{key}.weight", [rows, 512], 1

    def ffn(name, f):
        for kind in ("gate", "up", "down"):
            dims = [512, f] if kind == "down" else [f, 512]
            yield f"{name}.{kind}.weight", dims, 1

    yield "embedding.weight", [2048, 512], 1
    for j in range(3):
        yield from attention(f"dense.{j}")
        yield from ffn(f"dense.{j}.ffn", 1152)
    for j in range(5):
        yield from attention(f"core.{j}")
        for i in range(2):
            for k, dims in enumerate(([64, 512], [512, 64])):
                yield f"core.{j}.adapters.{i}.{k}.weight", dims, 1
    yield from ffn("wide", 128)
    for key in ("key", "value"):
        yield f"engram.{key}.weight", [512, 256], 1
    for j in range(5):
        for key in ("gate", "up", "down"):
            yield f"core.{j}.{key}", [512, 512], 29


def _index(limit=72):
    payload = 64561168
    entries, tensors = [], {}
    ix = dict(header=dict(config=boot.R1Architecture().pack_config(), tensors=entries),
              tensors=tensors, limit=limit, schema="r1-luv-v2", program_reserve=2**21,
              engram_bytes=2**29, expert_bytes=57461760, w4_bytes=64396800,
              cartridge_payload=payload, remaining=2**26 - 2**21 - payload,
              cart_sha256="1"*64, engram_sha256="2"*64)
    pos, exp, count, logical = 2048, 128, 0, 0
    for name, shape, planes in _matrices():
        size = planes * (1 + prod(shape)//2048*1032)
        row = dict(name=name, kind="w4", shape=shape, planes=planes,
                   offset=logical, nbytes=size, exponents=[0]*planes)
        entries.append(row)
        logical += size
        parts = []
        tensors[name] = dict(row, exp=exp, parts=parts)
        exp += planes
        stride = shape[1]//64
        step = 32*(limit//stride)
        for plane in range(planes):
            for start in range(0, shape[0], step):
                n = min(shape[0]-start, step)
                length = n//32*stride*1032
                parts.append([plane, start, n, pos, length])
                pos += length
                count += 1
    ix.update(exponents=exp-128, panels=count)
    scalars = [(f"core.{j}.router.weight", "w8", [29,512]) for j in range(5)]
    scalars.extend([(k, "f32be", [n,512]) for k,n in
                    (("attention_gain",18), ("ffn_gain",18), ("reread_gain",3))])
    scalars.extend([("final_gain", "f32be", [512]), ("route_offset", "f32be", [15,29]),
                    ("engram.filter", "f32be", [4,256]), (boot.ENGRAM, "f16be", [2**23,32])])
    for name, kind, shape in scalars:
        size = 14906 if kind == "w8" else prod(shape)*(4 if kind == "f32be" else 2)
        row = dict(name=name, kind=kind, shape=shape, planes=1, offset=logical, nbytes=size)
        logical += size
        entries.append(row)
        tensors[name] = row if name == boot.ENGRAM else dict(row, physical=pos)
        pos += (size+15)//16*16
    return ix


@pytest.mark.parametrize("limit", [36, 72, 96])
def test_v3_alias(limit):
    ix = _index(limit)
    v2 = boot.link(ix)
    ix.update(schema="r1-luv-v3", down_patch=dict(name="core.2.down", expert=13,
              columns=[44,87], size=1040, offset=640, sha256="a"*64))
    v3 = boot.link(ix)
    assert v3["transfers"] == v2["transfers"] and v3["tensors"] == v2["tensors"]
    assert v2["correction"] is None
    assert v3["correction"]["pairs"] == 2134672
    assert (v3["cold_commands"], v3["cold_bytes"]) == (33, 5258184)
    assert (v3["per_token_fixed"], v3["per_token_expert"]) == (1849344,11888640)
    assert v3["memory"]["rdram_margin"] == 3056
    assert v3["memory"]["after_program"] == 442424
    for key in ("dense.2.ffn.down.weight", "dense.2.attention.q.weight", "dense.1.ffn.up.weight"):
        assert v3["tensors"][key]["target"] == boot.STREAM
    assert v3["tensors"]["dense.2.ffn.up.weight"]["target"] == "coda"
    for cap in (65536,262144):
        data = boot.link(ix, limit=cap)
        # Reconstruct every resident extent from PI commands. Check each byte
        # in aligned units, including partial commands at bank boundaries.
        src = {}
        for start, dst, n in data["transfers"]:
            assert start%16 == dst%16 == n%8 == 0 and 0 < n <= cap
            for i in range(0,n,8):
                src[dst+i] = start+i
        assert len(src)*8 == data["cold_bytes"]
        for t in data["tensors"].values():
            if "rdram" in t:
                for j in range(0,t["size"],8):
                    assert src.pop(t["rdram"]+j) == t["cart"]+j
        assert not src


def test_fail_closed():
    ix = _index()
    for cap in (0, -8, 8, 262160):
        with pytest.raises(ValueError):
            boot.link(ix, limit=cap)
    ix.update(schema="r1-luv-v3", down_patch=dict(name="core.2.down", expert=13,
              columns=[44,87], size=1040, offset=624, sha256="a"*64))
    with pytest.raises(ValueError, match="patch"):
        boot.link(ix)
    ix["down_patch"]["offset"] = 640
    ix["tensors"]["dense.0.ffn.gate.weight"]["parts"][1][3] -= 8
    with pytest.raises(ValueError, match="physical"):
        boot.link(ix)
