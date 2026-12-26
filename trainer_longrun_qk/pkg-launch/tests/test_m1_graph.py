"""Check symbolic edges and sharing without constructing a native model."""
import json

import pytest


@pytest.mark.parametrize("passes", [2, 3])
def test_functional_topology(passes, monkeypatch):
    monkeypatch.setenv("KERAS_BACKEND", "torch")
    from n1stack.m1_graph import build
    from keras.models import model_from_json

    model = build(passes)
    encoded = model.to_json()
    restored = model_from_json(encoded)
    assert not restored.weights
    assert restored.output_shape == [(None, None, 2048), (5 * passes, 128)]
    graph = json.loads(restored.to_json())["config"]
    layers = {entry["name"]: entry["inbound_nodes"] for entry in graph["layers"]}
    assert len(layers["engram"]) == 1
    assert [n["kwargs"]["mode"] for n in layers["embedding"]] == ["gather", "project"]
    assert [n["kwargs"]["visit"] for n in layers["pass_code"]] == list(range(passes))

    def edges(layer, call):
        return [arg["config"]["keras_history"] for arg in layers[layer][call]["args"]]

    state = ["dense_1", 0, 0]
    for visit in range(passes):
        assert edges("pass_code", visit) == [state]
        state = ["pass_code", visit, 0]
        for letter, name in enumerate("ABCDE"):
            core = f"core_{name}"
            assert len(layers[core]) == passes
            site = 5 * visit + letter
            assert edges("anchor_mix", site) == [state, ["dense_1", 0, 0]]
            mixed = ["anchor_mix", site, 0]
            assert edges(core, visit) == [mixed, ["segment", 0, 0], ["pos", 0, 0]]
            state = [core, visit, 0]
            if visit:
                assert edges("update_gain", site - 5) == [state, mixed]
                state = ["update_gain", site - 5, 0]
    assert len(layers["update_gain"]) == 5 * (passes - 1)
    assert edges("dense_2", 0)[0] == state
    assert edges("route_loads", 0) == [
        [f"core_{letter}", visit, 1] for visit in range(passes) for letter in "ABCDE"
    ]
