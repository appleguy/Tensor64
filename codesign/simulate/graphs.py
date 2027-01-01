#!/usr/bin/env python3
"""graphs.py CONFIG.json OUT.keras.json: write the weight-free Keras graph a config describes.
routed -> keras_expert.py; dense -> repo codesign.event_sim.dense_keras (reused unchanged)."""
import json, os, sys
os.environ.setdefault("KERAS_BACKEND", "torch")
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/Volumes/sNVM/workspaces/Tensor64/repo")

def build(c):
    if c.get("num_experts"):
        from keras_expert import expert_graph
        return expert_graph(c)
    from codesign.event_sim.dense_keras import projection_graph
    return projection_graph(c)

if __name__ == "__main__":
    open(sys.argv[2], "w").write(build(json.load(open(sys.argv[1]))).to_json())
