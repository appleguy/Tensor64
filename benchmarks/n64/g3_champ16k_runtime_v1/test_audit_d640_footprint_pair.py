import json
from pathlib import Path

import pytest

from benchmarks.n64.g3_champ16k_runtime_v1.audit_d640_footprint_pair import (
    CAPTURES, STRICT, audit_capture, audit_memory, audit_tokens, fields,
)


DONE = ("T64BENCH,G3_SUSTAINED_DONE,tokens=128,prompt=128,kv_positions=255,"
        "rdram_highwater_bytes=6939952,heap_peak_used_bytes=5427480")
GUARD = "T64BENCH,G3_MEMORY_GUARD,checks=255,heap=ok,stack=ok"
FINAL = ("T64BENCH,X5_FINAL,rdram_highwater_bytes=6939952,heap_peak_used_bytes=5427480,"
         "heap_total_bytes=6876136,samples=257,guards=1")
USB = "T64SAMPLE,STACK,initial_bytes=544,painted_bytes=62848,observed_bytes=17232,paint_hit=1"
RESULT = {"done": DONE, "runtime_guard": GUARD}
TELEMETRY = "\n".join((DONE, GUARD, FINAL))


def test_memory_reconciles_without_double_charging_stack():
    m = audit_memory(TELEMETRY, USB, RESULT)
    assert m["strict_margin_bytes"] == STRICT - 6_939_952 == 657_528
    assert m["outside_arena_bytes"] + m["heap_peak_bytes"] == m["rdram_highwater_bytes"]
    assert m["stack_paint"]["observed_bytes"] == 17_232


@pytest.mark.parametrize("telemetry,usb,why", [
    (TELEMETRY + "\n" + DONE, USB, "expected one"),
    (TELEMETRY.replace("guards=1", "guards=0"), USB, "terminal memory"),
    (TELEMETRY.replace("6876136", "6876135"), USB, "accounting"),
    (TELEMETRY, USB.replace("observed_bytes=17232", "observed_bytes=65472"), "stack-paint"),
    (TELEMETRY, USB.replace("paint_hit=1", "paint_hit=0"), "stack-paint"),
])
def test_memory_rejects_bad_evidence(telemetry, usb, why):
    with pytest.raises(ValueError, match=why):
        audit_memory(telemetry, usb, RESULT)


def test_token_timing_and_oracle():
    prefix = "T64BENCH,G3_SUSTAINED_TOKEN,"
    records = [f"index={i},input=1,id=2,crc=01234567,total_ticks=60000000,ticks_per_sec=46875000"
               for i in range(128)]
    oracle = "\n".join(f"{i} 1 2 01234567" for i in range(128))
    telemetry = "\n".join(prefix + r for r in records)
    assert audit_tokens(telemetry, oracle, [fields(r) for r in records], 8192) == 7_680_000_000
    with pytest.raises(ValueError, match="oracle mismatch"):
        audit_tokens(telemetry, oracle.replace("127 1 2", "127 1 3"), [fields(r) for r in records], 8192)


@pytest.mark.parametrize("name", CAPTURES)
def test_retained_capture(name):
    base, build, run, oracle, vocab = CAPTURES[name]
    root = Path("/Volumes/NVM/Tensor64-Private/working") / base
    nm = Path.home() / ".local/share/n64-toolchain/bin/mips64-elf-nm"
    if not (root / run).is_dir() or not nm.exists():
        pytest.skip("retained evidence or N64 toolchain unavailable")
    receipt = json.loads(Path("codesign/capacity_1000/d640_retained_footprint_receipt.json").read_text())
    assert audit_capture(root / build / "g5l2", root / run, root / oracle, vocab, str(nm)) == receipt["captures"][name]
