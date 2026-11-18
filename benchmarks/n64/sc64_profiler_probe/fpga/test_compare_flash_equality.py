import hashlib

import pytest

import compare_flash_equality as m


def test_candidate_pins_input():
    with pytest.raises(ValueError, match="unexpected"):
        m.candidate(b"unknown")


def test_group_cover_and_compare_scope(monkeypatch):
    src = b"""    logic [23:0] current_address;
if ((mem_bus.address[23:0] != current_address)) ...
if ((mem_bus.address[23:0] == current_address)) ...
"""
    monkeypatch.setattr(m, "SOURCE_SHA", hashlib.sha256(src).hexdigest())
    read_only = m.candidate(src, 4, False)
    assert read_only.count("assign address_match_group[") == 6
    assert "mem_bus.address[23:20] == current_address[23:20]" in read_only
    assert "mem_bus.address[3:0] == current_address[3:0]" in read_only
    assert "(!(&address_match_group))" in read_only
    assert "(mem_bus.address[23:0] == current_address)" in read_only
    shared = m.candidate(src, 2, True)
    assert shared.count("assign address_match_group[") == 12
    assert "(mem_bus.address[23:0] == current_address)" not in shared
    assert "if ((&address_match_group))" in shared


def test_depth_stops_at_register_and_includes_enable():
    def lut(i, o):
        return {"type": "LUT4", "connections": {"A": [i], "Z": [o]},
                "port_directions": {"A": "input", "Z": "output"}}

    def ff(d, en, q):
        return {"type": "TRELLIS_FF", "connections": {"DI": [d], "CE": [en], "Q": [q]}}

    net = {"ports": {"mem_address": {"bits": [1]}},
           "netnames": {"counter": {"bits": [5]}},
           "cells": {"a": lut(1, 2), "b": lut(2, 3), "c": lut(4, 6),
                     "q": ff(3, "1", 4), "counter": ff(6, 2, 5)}}
    assert m.address_depth(net) == {"any_ff": 2, "counter_ff": 1}


def test_fusion_changes_only_read_write_rejection_predicate(monkeypatch):
    src = b"""    logic [23:0] current_address;
if (mem_bus.write || (mem_bus.address[23:0] != current_address)) reissue();
if (mem_bus.address[23:0] == current_address) program();
"""
    monkeypatch.setattr(m, "SOURCE_SHA", hashlib.sha256(src).hexdigest())
    fused = m.generated_candidate(src, "fused_8_True")
    assert "(* keep *) wire [2:0] read_group_match;" in fused
    assert "{mem_bus.write, mem_bus.address[7:0]} == {1'b0, current_address[7:0]}" in fused
    assert "mem_bus.address[23:16] == current_address[23:16]" in fused
    assert "if (!(&read_group_match)) reissue();" in fused
    assert "if (mem_bus.address[23:0] == current_address) program();" in fused
