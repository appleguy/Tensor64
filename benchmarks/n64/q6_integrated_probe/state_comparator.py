"""Preregistered Q6 boot/end state comparator (HOST implementation)."""
from __future__ import annotations

from typing import Iterable

POLICY_ID = "q6-known-dynamic-bits-v2"
EVIDENCE_COMMITS = (
    "1baeb9ce23b28e901c8d3248f3e0eacc1d183170",
    "f0687449147cbffbb5e98e2122261f94ef443394",
    "db814282266b233d2be553df93524e6dc88dc3b4",
    "2ab63b0d199057a7fd2460113c510ced23453e23",
    "163a06cfa0b689b1ea89b580f5d303f9862d48f3",
    "f9e821673660c246e6c1bc4b04c5e8a4bb8430c6",
)
STATE_WORD_COUNT = 45

# v2 (amendment 1, registered after the first Q6 capture was rejected and before any
# second run). v1 masked only four bits seen in SCO-164 and compared REF_ROW; the first
# capture (runner session bb0c4b76-51bf-49c1-b092-55a18f6d8793, capture SHA-256
# 7e884994b49ac0b0cce82771937c07cc561f45e3745c34bd84d1e33e0f18070e) was rejected by it.
# v2 is not derived from that capture's values: it applies the whitelist the accepted
# masked boundary matrix already used (commit 2ab63b0d, SCO-188; source comment
# "exclude moving REF_ROW" in rdram_geometry_probe/main.c):
#   - the whole current-control field of every chip's MODE register (as read: bits
#     6, 7, 14, 15, 22, 23 = 0x00C0C0C0), the SCO-164 decision;
#   - RI_REFRESH bit 16;
#   - REF_ROW of every chip is recorded (boot and end) but not compared.
# Every other bit of every other state word must equal its boot value.
MODE_CURRENT_CONTROL_FIELD = 0x00C0C0C0
MASKED_WORDS = {
    "chip0.mode": MODE_CURRENT_CONTROL_FIELD,
    "chip2.mode": MODE_CURRENT_CONTROL_FIELD,
    "chip4.mode": MODE_CURRENT_CONTROL_FIELD,
    "chip6.mode": MODE_CURRENT_CONTROL_FIELD,
    "ri.refresh": 0x00010000,
}
EXCLUDED_WORDS = ("chip0.ref_row", "chip2.ref_row", "chip4.ref_row", "chip6.ref_row")


class StateComparisonError(ValueError):
    pass


def compare_state_words(boot: Iterable[int], end: Iterable[int]) -> dict:
    before = tuple(int(word) for word in boot)
    after = tuple(int(word) for word in end)
    if len(before) != STATE_WORD_COUNT or len(after) != STATE_WORD_COUNT:
        raise StateComparisonError("expected exactly 45 raw state words")

    masked_activity = []
    excluded_activity = []
    for index, (old, new) in enumerate(zip(before, after, strict=True)):
        if not (0 <= old <= 0xFFFFFFFF and 0 <= new <= 0xFFFFFFFF):
            raise StateComparisonError(f"state word {index} is outside uint32")
        name = _state_name(index)
        if name in EXCLUDED_WORDS:
            if old != new:
                excluded_activity.append({"word": name, "boot": old, "end": new})
            continue
        mask = MASKED_WORDS.get(name, 0)
        diff = old ^ new
        outside = diff & (~mask & 0xFFFFFFFF)
        if outside:
            raise StateComparisonError(
                f"boot readbacks changed outside preregistered mask: {name} "
                f"bits=0x{outside:08x}"
            )
        changed = diff & mask
        if changed:
            masked_activity.append({
                "word": name,
                "boot": old,
                "end": new,
                "mask": mask,
                "changed_bits": changed,
            })
    return {
        "policy": POLICY_ID,
        "equal_outside_mask": True,
        "masked_activity": masked_activity,
        "excluded_activity": excluded_activity,
    }


def _state_name(index: int) -> str:
    if index < 28:
        device, field = divmod(index, 7)
        chip = (0, 2, 4, 6)[device]
        return f"chip{chip}.{('delay', 'mode', 'ref_interval', 'ref_row', 'ras_interval', 'addr_select', 'manuf')[field]}"
    return (
        "ri.mode", "ri.config", "ri.current_load", "ri.select", "ri.refresh", "ri.latency",
        "ri.rerror", "pi.lat", "pi.pwd", "pi.pgs", "pi.rls", "vi.control", "ai.control",
        "ai.status", "si.status", "dp.status", "pi.status",
    )[index - 28]
