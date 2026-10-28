#!/usr/bin/env python3
"""Check the candidate's schedule-specific SP-DMA accounting and no-run state."""
import json
from pathlib import Path


doc = json.loads(Path(__file__).with_name("q6_candidate_contract.json").read_text())
makefile = Path(__file__).with_name("Makefile.q6").read_text()
stack_entry = Path(__file__).parents[1] / "rdram_ras_probe" / "t64_stack_entry.S"
stack_source = stack_entry.read_text()
assert "LDFLAGS += -e,t64_stack_entry" in makefile
assert "$(BUILD_DIR)/t64_stack_entry.o" in makefile
assert "lui     $sp" in stack_source and "j       _start" in stack_source
assert doc["registration_eligible"] is False
assert doc["tick_preregistration"]["status"] == "NOT_REGISTERABLE"
assert doc["shape"]["rows"] == 32 and doc["shape"]["columns"] == 512
assert doc["shape"]["commands_per_sample"] == 8
assert "eight sequential" in doc["event_assumptions"]["commands"]
assert "no intended DMA/compute overlap" in doc["event_assumptions"]["input_dma"]
assert "t64-n64-runner" in doc["event_assumptions"]["direct_runner"]
assert doc["mailbox"]["format"] == "T64MBOX1 v2, 192-byte record, sequence 2"
assert doc["mailbox"]["targets"] == ["0x08000000 SRAM", "0x13f00000 cart SDRAM"]
assert doc["output_hash_contract"]["path"] == "q6_expected_output_hashes.json"
assert doc["tick_preregistration"]["status"] == "NOT_REGISTERABLE"
assert "do not use the first A/S/N run" in doc["tick_preregistration"]["bounded_route"][3]

for m in (1, 2, 4, 8):
    a = doc["schedules"]["A"]
    s = doc["schedules"]["S"]
    n = doc["schedules"]["N"]
    assert a["sp_dma_transfers"] == 19
    assert a["sp_dma_bytes"] == "8256 + 1184*M"
    assert (8 * 1024) + (8 * 128 * m) + (64 + 32 * m) + (2 * 64 * m) == 8256 + 1184 * m
    assert s["sp_dma_transfers"] == "16*M + 3"
    assert s["sp_dma_bytes"] == "64 + 9376*M"
    assert (8 * m) + (8 * m) + 1 + 2 == 16 * m + 3
    assert (8 * m * 1024) + (8 * m * 128) + (64 + 32 * m) + (2 * 64 * m) == 64 + 9376 * m
    assert n["sp_dma_transfers"] == 2
    assert n["sp_dma_bytes"] == "128*M"
    assert 2 * 64 * m == 128 * m
    assert n["macs"] == 0 and n["raw_ticks_must_not_be_subtracted"] is True

print("PASS q6 candidate schedule contract: A/S/N bytes and transfer counts for M=1/2/4/8")
