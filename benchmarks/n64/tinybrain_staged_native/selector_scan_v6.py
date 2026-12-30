"""Bind head_rsp DMA to the exact score writes retained by the joined token."""
from dataclasses import replace

from codesign.tick_e2e.joint_residency import FixedReservation


def bind_selector_scans(token, span, abi):
    """Keep the price inclusive even when the last scan follows packet release."""
    base, limit = span
    word, dst = abi["HEAD_SCORE_BYTES"], abi["HEAD_SCORES_ADDR"]
    if base & 15 or limit-base != abi["HEAD_SCORES_BYTES"]:
        raise ValueError("invalid linked selector window")
    events = {e.id: e for e in token.model.graph.events}
    sources = {}
    for r in token.reservations:
        if r.space != "rdram" or r.range[0] >= limit or r.range[1] <= base:
            continue
        if isinstance(r, FixedReservation) and r.band.role == "head":
            if r.acquire in sources:
                raise ValueError("ambiguous score producer")
            sources[r.acquire] = r
        elif r.band.role == "head":
            # head.h grants the entire window, including the unused tail.
            raise ValueError("head landing aliases selector window")
    payload = dict(token.sp_dma)
    first, cursor, pending = 0, base, []
    for i, (_, plan, _) in enumerate(token.streams):
        for ordinal, tx in enumerate(plan.transfers):
            if tx.band.role != "head":
                continue
            use, = tx.consumers
            key = f"{i}/{use}"
            r = sources.pop(key, None)
            if (r is None or r.address != cursor or r.range != (cursor, cursor+r.size) or r.size % word
                    or r.size <= 0 or r.range[1] > limit or r.id not in events[key].writes
                    or tx.band.row != first + (cursor-base)//word):
                raise ValueError("missing or noncontiguous selector source")
            pending.append(r)
            cursor += r.size
            visits = payload[key]["visits"]
            scans = [v for v in visits if v["op"] == "scan"]
            full = cursor == limit
            if not full and ordinal+1 < len(plan.transfers):
                if scans:
                    raise ValueError("premature selector scan")
                continue
            if (len(scans) != 1 or visits[-1] is not scans[0] or scans[0]["page"] != "head"
                    or scans[0]["dmem"]["scores"] != (dst, dst+limit-base)):
                raise ValueError("missing or inconsistent selector scan")
            reader = events[r.release]
            length = cursor-base
            if (length & 7 or (full and reader.id != key)
                    or (not full and reader.operation != "head.final_scan")
                    or any(s.release != reader.id or s.id not in reader.reads for s in pending)):
                raise ValueError("selector reader does not own score prefix")
            # The DMA starts at scores[0] even after earlier scans. Only
            # the winner's global index uses first. Offsets are in bytes.
            source = dict(dma=(base, dst, length), writeback=(base, cursor),
                          first=first, rows=length//word, reader=reader.id,
                          slices=tuple((s.id, s.address-base, s.size) for s in pending))
            scan = dict(scans[0], score_source=source)
            payload[key] = dict(payload[key], visits=(*visits[:-1], scan))
            first += length//word
            cursor, pending = base, []
    if sources or pending:
        raise ValueError("unconsumed selector source")
    return replace(token, sp_dma=payload)


# Author · Codex GPT-6 program_generalization · 01a2c377-692a-7e12-80d1-82a74a42227d · trial-r79.1
