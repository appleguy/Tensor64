import sys, time, torch, collections
import frontend as f

for label, choose in (("public definition as it is", False), ("with the gated-items shim", True)):
    spec, model = f.build("inputs/moe.json", choose)
    t = time.time()
    try:
        ep = f.export_layer(model, 0)
        c = collections.Counter(str(n.target) for n in ep.graph.nodes if n.op == "call_function")
        print(label, ": exported", len(ep.graph.nodes), "nodes", f"{time.time()-t:.1f}s")
        print(dict(c.most_common()))
    except Exception as e:
        print(label, ": EXPORT FAILED", type(e).__name__, str(e).strip().split("\n")[0][:300])
spec, model = f.build("inputs/moe.json")
try:
    ep = f.export_layer(model, 0, positions=4, dynamic=True)
    print("dynamic prompt length: exported; x", ep.graph_signature.user_inputs, [n.meta["val"].shape for n in ep.graph.nodes if n.name == "x"])
except Exception as e:
    print("dynamic prompt length: FAILED", type(e).__name__, str(e)[:300])
