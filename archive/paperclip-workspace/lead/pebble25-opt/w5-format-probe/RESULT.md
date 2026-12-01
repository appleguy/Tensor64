# Pebble-25M W5 group64: measured, not just priced

Bead `b-v2qma` · seat `tensor64-lead` · 2026-11-24 · host CPU only (no GPU, console,
SC64, admission, ROM, timing or N64 claim). Pinned checkpoint `6bf534a8…88188038`, 69/69.

The plan priced W5 at 40 B/group (the only width with a realistic 1 tok/s decode
budget) but left the row `recorded: false`: no measured fidelity. This fills it with
the same quantizer, prompts and metric as the W4/W6/W8 anchors, so the row is
comparable rather than merely adjacent.

## Result

| width | payload MB | cal KL (72 pos) | **eval KL (48 pos)** | eval argmax | vs W6 eval |
|---|---:|---:|---:|---:|---:|
| W8 GPTQ | 26.116 | 3.339e-4 | **5.8812e-4** | 0.9792 (47/48) | -15.1× |
| W6 GPTQ | 19.785 | 5.884e-3 | **8.8831e-3** | 0.9167 (44/48) | 1× |
| **W5 GPTQ** | **16.619** | **2.187e-2** | **3.8899e-2** | **0.9167 (44/48)** | **+4.38×** |
| W4 GPTQ | 13.454 | 1.103e-1 | **1.649e-1** | 0.8125 (39/48) | +18.6× |

W5 costs **4.38× W6's evaluation KL** and is **4.24× better than W4**; W8→W6 is
15.1× over two bits (3.89×/bit). So the curve is geometric at ~4.2-4.4× KL per bit
removed, which is a usable extrapolation rule rather than four unconnected points.

W5 storage, computed from the packed bytes (not from the plan): **15,828,000 B codes
+ 791,400 B FP16 scales = 16,619,400 B**, matching the plan's codes-only figure
exactly. Every pack→unpack round-trip in the quantizer's `return_storage` witness
passed, including the exact FP32 decode equality, so 40 B/group is a real container
and not an arithmetic hope.

## What this does and does not change

* It makes the W5 option decision-ready: at W5 + all-F16 resident state the analytic
  token time is 0.671911 s (-30.7% vs the W6 base 0.969924 s) with 18.70% compute
  headroom at exactly 1 tok/s, against W6's 2.44%.
* It does not settle admissibility. 3.89e-2 eval KL is ~66,000× the frozen 1e-6
  surrogate, but W6 (8.88e-3) is 8,883× over that same surrogate, so the surrogate
  still cannot discriminate and the real acceptance criterion is the owner question
  already batched for the 08:45 PST round. No recommendation is made here.
* Watch the argmax row: W5 ties W6 at 44/48 while its KL is 4.38× worse. Four of
  W6's five misses are near-ties that W5 also misses; KL is the sensitive metric
  here, top-1 on 48 positions is not.

## Validity guards (all three passed)

1. **Identity**: all-32-bit policy reproduces the FP32 reference — KL exactly 0.0,
   argmax 1.0.
2. **Anchors**: W8/W6/W4 reproduce the published 5.8812e-4 / 8.883070e-3 / 1.6488061e-1
   to ≤1e-4 relative, through this exact code path, on the evaluation metric.
3. **Container**: per-tensor `code_bytes == rows·groups·40`, scales 2 B/group,
   `payload_bytes` equals the plan's `physical_bytes` total, and pack→unpack returns
   the signed codes bitwise.

### A trap this probe hit, worth recording

The first run failed its own anchor guard. The published anchors are the **evaluation**
KL values; my first comparison used calibration and got W6 = 5.884e-3 instead of
8.883e-3. The numbers are easy to confuse: **W6 calibration is 5.8845e-3 while W8
evaluation is 5.8812e-4** — same digits, one decade apart. The guard fired instead of
producing a plausible-looking wrong W5 row. Anchor comparisons now use the evaluation
metric explicitly, and the metric is recorded in the receipt (`anchor_metric`).

## Limits

* Five invented prompts, 72 calibration and 48 evaluation positions, both drawn from
  the same harness the anchors use. No held-out or blinded panel exists, so this is a
  fidelity *delta* on a fixed small sample, not a quality claim.
* Teacher-forced scoring against FP32 teacher tokens, single seed, CPU.
* Quantizer is the Web lane's GPTQ group64 with 5 bits admitted in a vendored copy;
  `bits not in (4,6,8)` was the only change (source and patched SHAs are in the
  receipt). Nothing about RSP decoding, packing layout for real hardware or the PI
  stream is claimed here — the 40 B/group is a byte-accounting fact, not a kernel.

## Files and commands

```
w5-format-probe/pebble25_w5_probe.py        # this measurement
w5-format-probe/PEBBLE25_W5_FIDELITY.json  # receipt (anchors, rows, per-tensor records)
w5-format-probe/gptq_group64.py            # vendored, 5 bits admitted
w5-format-probe/wbit_packing.py            # vendored, 5 bits admitted
```

Run (interpreter that has torch is the runtime default):

```
/Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 pebble25_w5_probe.py \
    --out PEBBLE25_W5_FIDELITY.json          # 36.0 s host CPU
```

Sources read-only: `web-runs/t64-pebble25-quality-20261121/{pebble25_mixed_quant.py,
gptq_group64.py,wbit_packing.py}` (SHAs in the receipt). Nothing written into that
directory; the vendored copies live here.
