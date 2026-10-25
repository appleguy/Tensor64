# Independent soft-label / paired-seed review RESULT

**Scope:** CPU-only, independent code audit of `soft_label_cache_audit.py`,
`paired_kd_analysis.py` and `paired_kd_power.py` (plus original tests).
**Evidence class:** SYNTHETIC/TOY tests and ANALYTIC checks only. No
PHYS/EMU/SIM-TICK timing, GPU, WRX80, SC64 or real training data were used.
Reviewed code at worktree commit `6ed1d4e7`; no canonical checkout edits,
frozen prediction/freeze packet modifications, or pushes.

## Test-first method and observations

All hypotheses below were written as independent pytest cases in
`experiments/teacher_transfer_v1/tests/test_independent_review_softlabel_paired.py`
**before** editing production code. Initial **SYNTHETIC/TOY red** run:
**14 failed, 6 passed, 7 warnings**, exit 1; see command/report
`/tmp/t64indreview-red.log` on Mac Pro. Five invalid-dimension variants and
three nonfinite-gain variants deliberately count as separate pytest cases.
After minimal changes, **SYNTHETIC/TOY green** review suite:
**20 passed**, exit 0, `/tmp/t64indreview-green.log`.
Prior to code commit, all affected suites together yielded
**119 passed**, exit 0, `/tmp/t64indreview-touched.log`
(`test_soft_label_cache_audit.py`, `test_paired_kd_analysis.py`,
and `test_independent_review_softlabel_paired.py`).

The broader `python3 -m pytest experiments/teacher_transfer_v1/tests`
attempt with existing project `.venv` could **not collect**:
**14 import/collection errors** because that environment lacks PyTorch
(`ModuleNotFoundError: torch` in unrelated suites), exit 2,
`/tmp/t64indreview-suite.log`. This is an **environmental verification gap**,
not evidence that those production assertions failed. No installations,
GPU launches, or modifications to other agents' environments were made.

## Findings table

Here **CONFIRMED** means reproduced against unmodified accepted code and fixed,
**REFUTED** means the initial independent test passed, and **INCONCLUSIVE**
means evidence does not support a final inference. Severities assess the
potential effect on *pre-registration trust*, not runtime impact.

| Hypothesis | Outcome | Severity | Test evidence (file line) | Code evidence / commit |
|---|---|---|---|---|
| H01: zero student softmax support can yield NaN or ill-defined log/bucket objectives | **CONFIRMED** | HIGH | `test_independent_review_softlabel_paired.py:39` | `soft_label_cache_audit.py:116-128` fail-closed before reconstruct; `6ed1d4e7` |
| H02: capped-Zipf fails when omitted tail is exactly zero | **REFUTED** | LOW | `test_independent_review_softlabel_paired.py:46` | `soft_label_cache_audit.py:324-373` existing construction handles this case; no fix |
| H03: float tolerance accepts positive missing mass even though rank-32 probability is exactly zero | **CONFIRMED** | MEDIUM | `test_independent_review_softlabel_paired.py:54` | `soft_label_cache_audit.py:302-323` impossible tail fails closed; `6ed1d4e7` |
| H04: fractional/bool/impossible k or vocabulary lead to invalid byte estimates | **CONFIRMED** | MEDIUM | `test_independent_review_softlabel_paired.py:61` | `soft_label_cache_audit.py:89-99` dimension guards; `6ed1d4e7` |
| H05: fixed-linear 8-bit quantization can make every retained top ID zero and pass a loose verifier | **CONFIRMED** | HIGH | `test_independent_review_softlabel_paired.py:66` | `soft_label_cache_audit.py:212-249` zero-retained-mass refusal; `6ed1d4e7` |
| H06: fractional document counts are accepted as power-panel sizes | **CONFIRMED** | MEDIUM | `test_independent_review_softlabel_paired.py:76` | `paired_kd_power.py:60-71` integer counts; `6ed1d4e7` |
| H07: NaN/Inf gains are accepted, contaminating power output | **CONFIRMED** | MEDIUM | `test_independent_review_softlabel_paired.py:82` | `paired_kd_power.py:60-71` finite gains; `6ed1d4e7` |
| H08: non-Gaussian seed-effect sensitivity request is silently ignored | **CONFIRMED** | MEDIUM | `test_independent_review_softlabel_paired.py:87` | `paired_kd_power.py:69-90` Gaussian default or variance-normalized Student-t3; `6ed1d4e7` |
| H09: projection accidentally truncates teacher top-k before P1 collision aggregation | **REFUTED** | HIGH if present | `test_independent_review_softlabel_paired.py:95` | `soft_label_cache_audit.py:32-47,100-115` projection precedes selection; no fix |
| H10: sign-flip computation mishandles n=5 exact-test floor/ties | **REFUTED** | HIGH if present | `test_independent_review_softlabel_paired.py:105` | `paired_kd_analysis.py:207-217` exact enumeration; no fix |
| H11: multiple primary arms may each use full 5-seed alpha | **REFUTED** | HIGH if present | `test_independent_review_softlabel_paired.py:111` | `paired_kd_analysis.py:353-371` allocated weights, 5-seed gate; no fix |
| H12: modeled cache record incorrectly mixes bits/bytes or GB/GiB | **REFUTED** | MEDIUM if present | `test_independent_review_softlabel_paired.py:122` | `soft_label_cache_audit.py:89-99` modeled record, decimal byte totals; **not the real writer schema**; no fix |
| H13: fp16 log-prob encoding underflows near minimum positive float64 | **REFUTED** | MEDIUM if present | `test_independent_review_softlabel_paired.py:130` | `soft_label_cache_audit.py:54-89` values stay positive in tested extreme; no fix |

## Interpretation and critical caveats

* **ANALYTIC:** A five-seed sign-flip test has a smallest positive one-sided
  p-value of 1/32; the registered look alpha is 0.03125, so two equal-weight
  primary contrasts cannot pass that look. This tests code fidelity only,
  **not** whether seed exchangeability/symmetry is defensible in reality.
* **ANALYTIC:** The `storage_bytes` function prices a hypothetical
  fixed-record student-ID layout with float32 mass+tail. It is **not**
  `kd_cache_v1.py`'s actual packed cache format. Replacing measured IO or
  writer bytes with these theoretical storage estimates remains prohibited.
* **SYNTHETIC/TOY:** A Student-t3 alternative stresses heavy-tailed paired
  training-seed responses while matching Gaussian *variance*. Shared-document
  and seed-document effects remain Gaussian; the real analyzer uses a literal
  crossed bootstrap whereas the power approximation uses a Gaussian conditional
  document bootstrap. Neither sensitivity simulation is empirical power.
* The soft-label metrics API consumes **probabilities, not logits**.
  Zero student probabilities now fail closed. For legitimately extreme logits,
  future users need a dedicated log-sum-exp logits API, **not** silently clipped
  zero probabilities. The verifier also rejects fully collapsed retained
  top-k probabilities, even under loose reconstruction tolerances.
* **UNKNOWN:** actual full teacher logits and P1-tail support, measured KD/CE
  seed-effect distribution, cross-seed dependence and symmetry, source of
  independent bootstrap variance estimates, true storage/IO layout, receipt
  authenticity, and exact-once scorer integration. No test here certifies
  prospective real-data pre-registration, empirical Type I control, or
  performance/quality outcomes.

## RESULT

**Built:** test-first adversarial CPU regression suite with
**SYNTHETIC/TOY 13 review hypotheses** and **20 pytest cases**, targeted
cache/verifier validation fixes, fail-closed power inputs, Student-t3 sensitivity,
and methodology documentation. Code commit: `6ed1d4e7`.

**Evidence paths:** the three test paths and two production paths above;
`PAIRED_KD_ANALYSIS_README.md` §Power simulation caveats;
`soft_label_cache_audit_RESULT.md` §Bytes/position and §UNKNOWN;
the three Mac Pro pytest logs quoted above.

**Decision recommendation:** **CONDITIONAL ACCEPT** for designing a fresh
pre-registration and CPU-only sensitivity checks; **DO NOT** treat the current
soft-label precision rankings or simulated power as empirically validated
training gates. t64-codesign should review/adopt `6ed1d4e7`, and t64-training
must acquire truly independent full-softmax/P1 reference and repeated-seed
variance data, confirm symmetry assumptions, verify writer bytes, and run the
broader suite in a pre-existing PyTorch-capable CPU environment before relying
on these modules for a frozen experiment.

**Still UNKNOWN:** empirical KD gain, real teacher tail, real seed-effect
distribution, false-positive coverage on a real panel, and broad PyTorch suite.
**No GPU/WRX80/console use or private reads occurred.**

STATUS: DONE
