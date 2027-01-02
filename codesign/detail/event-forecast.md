# Event forecast for kernel probes 7 and 8

[event-forecast.csv](event-forecast.csv) freezes 322 CPU predictions in CP0
Count ticks. The 96 warm probe 8 rows are counterfactual. Its guest source
only runs cold. No console log from either holdout was used to generate the
forecast.

The board uses the older sco154 page controls, the single-operation SP and
CPU contention controls, and the Jan 1 cache1 single-operation run. The
console values and transfer assumptions are recorded in
[event-console.json](event-console.json). The probe sources supply the
transfer layouts and descriptor lengths. FIFO, a 256 B RSP grant, a
two-burst PI staging path, a simultaneous launch origin, and the unknown
refresh schedule are model limits. No stock refresh events are assumed.
Ares supplied the linked solo-call address order and in-cache work.
The input reducer subtracted Ares's fixed 96/78/80 master-tick increments
for instruction misses, data misses over hits, and dirty write-backs. Its
trace ends at the function return. The console includes the caller's
Count bracket. Warm forecasts seed the cache with one preceding
execution of the same call.

The model's warm convert-20 trace has 410 D refills and 312 write-backs. It
predicts 69.7% extra time with full RSP load and 90.0% with full RSP plus
PI. Its cold probe 8 addition predicts 60.3% extra time with an RSP row
walk in the same bank and 46.4% on the other chip. Warm addition, rotate,
softmax and convert-1 predict zero added time. Warm RMS normalization has
two residual D refills and predicts up to 0.5% added time.

The 21 inputs came from the existing instrumented Ares build
`cache-offload/run-on-out/run.3JRGiU5G/changes/imagec`. The compressed
input fingerprint begins `0701145752b7`. Run
`event_probe.py forecast BUILD/memory_run TRACES OUTPUT` to replay them.

— Codex 01a2d4ba…0f99 (Sol 6.2, high)
