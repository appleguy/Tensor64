#!/usr/bin/env python3
"""Audit the actual C2K rspq text/data blobs in an uncompressed C2K .z64."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

U32 = struct.Struct(">I")
OVERLAYS = ("rsp_scaled_i4", "rsp_attention_kv")


class Elf:
    """Read linked data via ELF32 big-endian sections and the static symtab."""
    def __init__(self, path: Path):
        self.raw = path.read_bytes()
        if self.raw[:7] != b"\x7fELF\x01\x02\x01":
            raise ValueError(f"expected a big-endian ELF32: {path}")
        shoff, = U32.unpack_from(self.raw, 32)
        entsize, count = struct.unpack_from(">HH", self.raw, 46)
        layout = struct.Struct(">10I")
        if entsize != layout.size:
            raise ValueError(f"unexpected section header size: {entsize}")
        self.sections = [layout.unpack_from(self.raw, shoff + n * entsize) for n in range(count)]
        self.symbols = {}
        for _, kind, _, _, off, size, stridx, _, _, step in self.sections:
            if kind != 2:
                continue
            st = self.sections[stridx]
            names = self.raw[st[4]:st[4]+st[5]]
            for p in range(off, off+size, step):
                label, value, _, _, _, sec = struct.unpack_from(">IIIBBH", self.raw, p)
                name = names[label:names.index(b"\0", label)].decode()
                if sec:
                    self.symbols[name] = value, sec

    def blob(self, name: str, kind: str) -> bytes:
        address, sec = self.symbols[f"{name}_{kind}_start"]
        length, _ = self.symbols[f"{name}_{kind}_size"]
        _, _, _, vma, off, section_size, *_ = self.sections[sec]
        rel = address - vma
        if not 0 <= rel <= section_size - length:
            raise ValueError(f"out-of-range blob: {name}_{kind}")
        return self.raw[off+rel:off+rel+length]


def get_blobs(elf: Path):
    e = Elf(elf)
    return {ovl: (e.blob(ovl, "text"), e.blob(ovl, "data"))
            for ovl in ("rsp_queue", *OVERLAYS) if ovl+"_text_start" in e.symbols}


def audit(elf: Path, rom: Path) -> dict:
    image = rom.read_bytes()
    blobs = get_blobs(elf)
    qtext, qdata = blobs["rsp_queue"]
    # Identify rspq_load_overlay from its save-state prologue instead of
    # relying on an absolute link address. Words after ADDU are the saved-state
    # length load, physical address load, JAL DMAOutAsync and the offset load.
    candidates = []
    for pc in range(0, len(qtext) - 24, 4):
        words = struct.unpack_from(">6I", qtext, pc)
        if (tuple(word >> 26 for word in words) == (0, 37, 35, 3, 37, 0)
                and words[0] & 63 == 33 and words[1] & 0xffff == len(qdata) + 2
                and words[2] & 0xffff == len(qdata) + 4 and words[4] & 0xffff == len(qdata)):
            candidates.append((pc, words[0]))
    if len(candidates) != 1:
        raise ValueError(f"rspq page-load entry signature drift: {candidates}")
    pc, opcode = candidates[0]
    entries = {}
    for ovl, (text, data) in blobs.items():
        if text[:len(qtext)] != qtext:
            raise ValueError(f"queue text prefix mismatch: {ovl}")
        start = image.find(text + data)
        if start < 0:
            raise ValueError(f"missing contiguous text/data payload in uncompressed ROM: {ovl}")
        image_hits = dict(text=start, data=start+len(text))
        entries[ovl] = dict(imem_bytes=len(text), imem_free_bytes=4096-len(text),
                            dmem_load_bytes=len(data), rom_offsets=image_hits)
        if ovl != "rsp_queue":
            saved = struct.unpack_from(">H", data, len(qdata)+2)[0] + 1
            commands = []
            for (desc,) in struct.iter_unpack(">H", data[len(qdata)+16:]):
                if not desc:
                    break
                commands.append(dict(pc=f"{(desc & 0x3ff) * 4:03x}", bytes=(desc >> 8) & 0xfc))
            entries[ovl].update(commands=commands, overlay_text_dma_bytes=len(text)-len(qtext),
                                overlay_data_dma_bytes=len(data)-len(qdata),
                                saved_state_dma_bytes=saved,
                                text_sha256=hashlib.sha256(text).hexdigest())
    a, b = (entries.get(k) for k in OVERLAYS)
    floor = None
    if a and b:
        floor = {
            k: (src["saved_state_dma_bytes"] + dst["overlay_text_dma_bytes"]
                + dst["overlay_data_dma_bytes"]) // 8
            for k, src, dst in (("gemv_to_attention", a, b), ("attention_to_gemv", b, a))
        }
    return dict(evidence="HOST", elf=str(elf), rom=str(rom),
                rom_sha256=hashlib.sha256(image).hexdigest(),
                load_overlay_entry=dict(pc=f"{pc:03x}", opcode=f"{opcode:08x}"),
                blobs=entries, unloaded_dma_service_rsp_cycles=floor)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("elf", type=Path)
    p.add_argument("rom", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.elf, args.rom), indent=2))


if __name__ == "__main__":
    main()
