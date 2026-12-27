"""Weight-free Keras Functional topology for the native M1 trainer."""
import argparse
from pathlib import Path

import keras


@keras.saving.register_keras_serializable(package="N1Stack")
class M1Native(keras.layers.Layer):
    """A native operation with shape information for graph consumers."""

    def __init__(self, op, native, **kwargs):
        super().__init__(**kwargs)
        self.op = op
        self.native = native

    def get_config(self):
        return {**super().get_config(), "op": self.op, "native": self.native}

    def compute_output_spec(self, *inputs, mode=None, **_):
        if self.op == "route_loads":
            return keras.KerasTensor((len(inputs), inputs[0].shape[0]), dtype="int64")
        b, t = inputs[0].shape[:2]
        if mode == "project":
            return keras.KerasTensor((b, t, 2048), dtype="float32")
        hidden = keras.KerasTensor((b, t, 512), dtype="float32")
        if self.op == "core":
            return hidden, keras.KerasTensor((self.native["experts"],), dtype="int64")
        return hidden

    def call(self, *inputs, **kwargs):
        raise NotImplementedError("M1 topology describes the native trainer forward")


def build(passes):
    if passes not in (2, 3):
        raise ValueError("M1 uses two or three passes")

    def layer(name, op=None, **native):
        return M1Native(op or name, native, name=name)

    ids, segment, pos = inputs = [
        keras.Input(shape=(None,), dtype="int64", name=name)
        for name in ("ids", "segment", "pos")
    ]
    # The same native parameter backs gather and the tied output projection.
    table = layer("embedding", parameter="embedding.weight", width=512, vocab=2048)
    state = table(ids, mode="gather")
    state = layer("dense_0", "dense", module="dense.0", gain_site=0)(state, segment, pos)
    state = layer("engram", module="engram")(state, ids, pos)
    anchor = layer("dense_1", "dense", module="dense.1", gain_site=1)(state, segment, pos)
    state = anchor

    cores = [
        layer(f"core_{letter}", "core", module=f"core.{i}", experts=128, top_k=16,
              expert_width=128, shared_up=64, shared_ffn=192, early_routing=True,
              extra_read=letter == "E")
        for i, letter in enumerate("ABCDE")
    ]
    pass_code = layer("pass_code", parameter="m1_pass_embed", initial=0)
    mix = layer("anchor_mix", state_parameter="m1_state_mix", anchor_parameter="m1_anchor_mix",
                state_initial=1, anchor_initial=0)
    gain = layer("update_gain", parameter="m1_update_gain", initial=0, bound=0.1,
                 formula="z + 0.1*tanh(v)*(z-u)")
    loads = []
    for visit in range(passes):
        state = pass_code(state, visit=visit)
        for letter, core in enumerate(cores):
            site = 5 * visit + letter
            mixed = mix(state, anchor, site=site)
            block, counts = core(mixed, segment, pos, visit=visit, site=site)
            state = gain(block, mixed, index=site - 5) if visit else block
            loads.append(counts)

    state = layer("dense_2", "dense", module="dense.2", gain_site=5 * passes + 2)(state, segment, pos)
    state = layer("final_norm", parameter="final_gain")(state)
    logits = table(state, mode="project")
    route_loads = layer("route_loads")(*loads)
    return keras.Model(inputs, [logits, route_loads], name=f"M1-{passes}P")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes", type=int, choices=(2, 3), required=True)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    topology = build(args.passes).to_json()
    with args.output.open("x") as output:
        output.write(topology + "\n")


if __name__ == "__main__":
    main()
