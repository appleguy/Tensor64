# L1 R1 interchange

Change the model in [architecture.py](architecture.py) and [model.py](model.py). The first defines the supported program and the second supplies its executable forward. The ONNX bundle is the persisted FP32 semantic graph. Training keeps PyTorch autograd, the sparse Engram update and the device-specific expert dispatch. Tick schedules the validated program against an explicit device profile. The [packed image](rsp-layout-20261212.md) is a separate physical representation.

## Reproduce one graph

Use a host environment with PyTorch and [the optional packages](requirements-interchange.txt). The verified combination used PyTorch 2.15.0 on arm64. Leave the running trainer environment unchanged. From the repository root, pass the original checkpoint path and its independently recorded SHA-256. Use a fresh output directory for each graph.

```sh
python -m trainer_core.l1.interchange "$T64_L1_STATE" "$T64_L1_ONNX" --sha256 "$PARENT_SHA256"
PYTHONPATH="$PWD:$PWD/codesign" python -m pytest -q trainer_core/l1/tests/test_interchange.py
```

With `T64_L1_STATE`, `T64_L1_TUNE` and `T64_L1_ONNX` exported, the last test runs the actual CPU reference experts and ONNX Runtime on a row including padding. Without those assets the standalone unit tests still check ties, high load and zero live tokens. The graph-mutation tests require the ONNX directory. For a complete timing comparison, run the following with `PYTHONPATH` including both repository root and `codesign`.

```python
import os
from event_sim.l1_r1 import simulate_onnx, T

result, schedule, graph = simulate_onnx(
    os.environ["T64_L1_ONNX"],
    checkpoint_sha256=os.environ["PARENT_SHA256"],
    config=T.Config(shape="deep512", adapters="both", gemv_mmac=200),
)
print(result["onnx_source"], result["traffic"], result["wall_ms"])
```

## Contract

* One row. `ids`, `segment` and `pos` are int64 [1,128]. Supply vocabulary IDs 0–2047. Give each document a distinct segment and reset positions to zero at each start. Use −1 for padded segments and positions. Loss masking belongs to the trainer. Padded logits have no supervised interpretation.
* Outputs are FP32 `logits` [1,128,2048], int64 `loads` [15,29] and ordered int64 `pairs` [15,1,128,2] with −1 at padding. Each live position contributes exactly two assignments per site. ONNX [TopK](https://onnx.ai/onnx/operators/onnx__TopK.html) orders equal scores by lowest index. The eager reference uses stable descending order.
* The [PyTorch exporter](https://docs.pytorch.org/docs/2.15/onnx.html) emits opset 23, separate external weights and standard [Attention](https://onnx.ai/onnx/operators/onnx__Attention.html) with 8 query heads, 4 KV heads and an explicit mask. Each of 18 visits writes private K/V. Each pass's second E read takes a new query and the two **same** SSA inputs for K/V. The verifier checks this relation, mask shape, head geometry, shared weights, router order, architecture, checkpoint and asset identities. A checkpoint digest binds the supplied local source. Retain the manifest with its original provenance.
* The lowering evaluates fixed rows, zeros missing memory features before delayed taps, gathers the chosen expert weights and clears inactive changes. This is expensive in memory traffic. Preserve the grouped kernel and compacted live rows in the trainer. Keep optimizer state, segment sampling, QAT and resume outside the graph.
* The graph check targets the pinned emitter. A different rewrite can be mathematically equivalent and still fail these structural checks. Keep optimizations off while exporting. Apply optimizer passes to a derived copy and compare numerical outputs, ordered pairs, padding, tie and intervention fixtures before accepting it. The checks do not prove numerical equivalence or validate arbitrary external graphs.

## Reading measurements

The F128 step-61,184 bundle exported 4,528 nodes and 1,585,307,340 external bytes. On 64 tune rows and two boundary rows, ORT CPU agreed on 124,755 active pairs and all top token IDs. Maximum absolute logit difference was 0.00003052. A 29-way tie fixture forced every live token to experts 0 and 1. Replace router initializers **before** optimizing the controlled graph. A session-time override alone failed that control on the optimized session. No ORT training or GPU speed claim follows.

The three-pass schedule matched all 4,863 spans of the ordinary SIM path. This verifies the binding. Host timing is never imported as a console calibration. Repeated full-training checkpoint tests, INT8 histories, fixed-point export and hardware evidence have separate receipts in `codesign/l1-20261211` at the workspace root.
