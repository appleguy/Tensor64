import pytest

from map_flash_integrated import graph_depth


def lut(inputs, out):
    return {"type": "LUT4", "connections": {"A": inputs, "Z": [out]},
            "port_directions": {"A": "input", "Z": "output"}}


def ff(q, d="0", ce="1"):
    return {"type": "TRELLIS_FF", "connections": {"Q": [q], "DI": [d], "CE": [ce]}}


def fixture():
    address = list(range(1, 25))
    return {
        "netnames": {
            "flash_mem_bus.address": {"bits": address + [80, 81, 82]},
            "memory_flash_inst.counter": {"bits": [40, 41, 42]},
        },
        "cells": {
            **{f"a{n}": ff(n) for n in address},
            "x": lut([1, 8], 25),
            "y": lut([25, 5], 26),
            "beyond_ff": lut([40], 27),
            "c0": ff(40, ce=26),
            "c1": ff(41, d=25),
            "c2": ff(42, d=27),
        },
    }


def test_registered_path_counts_reconvergence_and_ce():
    assert graph_depth(fixture()) == {"any_ff": 2, "counter_ff": 2}


def test_reject_counter_endpoint_not_registered():
    net = fixture()
    del net["cells"]["c2"]
    with pytest.raises(ValueError, match="registered"):
        graph_depth(net)


def test_reject_cycle_reachable_from_address():
    net = fixture()
    net["cells"]["x"] = lut([1, 26], 25)
    with pytest.raises(ValueError, match="cyclic"):
        graph_depth(net)
