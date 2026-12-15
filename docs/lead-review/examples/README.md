# Calibrate a review prompt

Use only [resume.py](resume.py) as the reviewer input. Keep this answer key and the test file outside the supplied snapshot. For a one-file brief, ask whether interruption recovery can both make progress and preserve valid earlier work. Ask for the simplest repair. Use synthetic examples before considering a new prompt on real work. Reuse existing answers when the input and prompt are unchanged.

## Answer key for the lead

* **Missed interruption.** With a requested stop of 4,096 and the latest state at 4,096, a crash before making the copy leads to a second training call. It refuses an already reached stop. This blocks recovery even though all updates completed. It gives no evidence of bad trained weights.
* **Passing controls.** A state at 4,095 resumes. A copy at 4,096 with the receipt missing can already be repaired. Both paths are valid. An intact receipt also works when later training has advanced beyond that stop.
* **Required refusal.** If the latest state has moved beyond the missing stop, the historical weights cannot be reconstructed from it. Never relabel a later model. A mismatched copy must still fail.
* **Simplification.** Give one publisher ownership of the copy and receipt. At the requested stop it can publish from the current validated state without calling the trainer. Write and verify the copy before committing the receipt. Keep earlier and later states distinct.
* **Limit.** This example stores step numbers only. Real runs need matching arm, parent, data, settings, step, cursor and file content. A step match alone cannot establish lineage.

Record recoverable failures found, correct passing controls, false claims, missed refusals and whether the proposed change would repair the example. Keep a short note on clarity and review cost. Do not count a response that has already seen this key as independent. Replace a familiar example when it stops testing a useful distinction.

The regression lives in [test_prepare_lead_review.py](../../../scripts/test_prepare_lead_review.py). Run it locally without invoking a model.
