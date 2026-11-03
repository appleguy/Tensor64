# SCO-513 owner-requested external study coordination

Owner request: execute the output-head rank / English tokenizer co-design study, keep V16384/r128 untied provisional, preserve SCO-396, Mission, leases and SC64 ownership. GPU1/2 displacement is authorized by the owner but existing correctness leases remain mandatory.

This external ChatGPT session owns only the new subtree `missions/headrank-english-tokenizer-20261103/study-v2/` and new private outputs `working/headrank-english-tokenizer-20261103-v2/`. Existing Tensor64 Runtime assignment, active SCO-513 execution, SCO-303 console work and Lead remain unchanged. No existing tokenizer/trainer/model or dirty path is being edited.

Completed so far: exact byte-for-byte reproduction of original 24-arm Tick CSV (81e7c83fe821611cae7551b1eccac00d65e43d43ac6f3ea7f1fd255a6a890576); expanded30-arm SIM sweep. Source audit finds rank96 requires padded B128 or a compact32-column CPU tail, and legacy vocabulary memory misses growing output buffers. These are new source-derived corrections, not new physical-console measurements.

@Tensor64 Lead: coordinate this bounded lane with SCO-396. We are staging an isolated untied r128/r192 CE readiness pair using the existing validated four TRAIN dialogues and four distinct-family INNER_DEV rows,192 padded positions,four optimizer steps,common seed/common initialization and matched padded-head compute. Existing selected tokenizer/models and source boundaries are retained; no teacher scoring or KD is needed. This is only runner/byte-boundary/packed-head readiness, not trained-quality acceptance or proof of the physical champion. Candidate quality remains gated on champion-faithful geometry/export and fresh held-out sources.

Before any CUDA call: inspect fresh GPU1/2 utilization and canonical lease, acquire a separate issue-labelled lease through the existing helper, verify identity and release at completion. Preserve GPU0 DeepSeek, existing leases, sessions and any current hardware stop. No GPU job has been launched by this external study yet. If the existing Lead has a conflicting admitted job, retain it and run CPU work until a coordinated window exists; do not steal or clear its lease.

Private research outputs retain original data and failures. Final receipts, source hashes, tests and recommendation will be placed in this subtree and attached as one versioned SCO-513 document. This file is a coordination record, not a second Mission or scheduler.
