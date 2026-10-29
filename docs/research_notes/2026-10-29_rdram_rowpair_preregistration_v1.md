# Preregistration: matched RDRAM row-pair probe

**Status: frozen before any capture. Evidence class: ANALYTIC predictions plus HOST-BUILD.** No physical capture exists. The expected outcomes below are fixed before Lead console execution. This preregistration has no independent review.

## Question and primary endpoint

Does a shared one-load-per-iteration loop reproduce the same 2 KiB row-conflict excess across the stock and geometry address definitions, and do per-repetition cached-null subtractions account for the offset in the old absolute window totals?

For each load geometry and repetition, compute `target_ticks - paired_null_ticks`. The primary locality effect is the median of the per-operation null-subtracted 2 KiB-conflict cost minus the matched same-row cost, reported separately for the stock pair definitions and geometry pair definitions. The raw Count start/end/delta for both rows remain primary evidence; subtraction never replaces them. Store rows and the 1 MiB/2 MiB crossings are secondary endpoints.

## Fixed predictions

1. **Load row conflict:** expect a positive excess of 3.5–4.0 Count ticks per one 32-bit access, or 7.0–8.0 ticks for a complete two-access A/B cycle. This is about a 20–25% increase over the paired-null-subtracted same-row service cost in the earlier summaries. The prior stock and geometry deltas were 3.77 and 3.78 ticks per access respectively.
2. **Same-row pair spacing:** expect the stock `+64` pair and geometry `XOR 8` pair to agree within 5% after cached-null subtraction. Both remain within one row under the source geometry assumptions.
3. **Bank/selector crossing:** expect the 1 MiB bank-crossing and 2 MiB adjacent-selector load costs to stay within ±5% of the geometry same-row cost in this serial CPU window. A larger effect would show this tested mapping/path is sensitive to those crossings; it would not prove a universal placement rule.
4. **Stores:** no trusted 2 KiB store penalty exists in the cited records. Prediction is directional only: if the store kernel exposes the same row behavior, 2 KiB conflict should be slower than same-row. Bank/selector crossings are predicted within ±5%; a 5–25% conflict effect is the pre-registered exploratory range. Stores cannot replace the primary load comparison.
5. **Count/VI calibration:** on a standard NTSC console, predict an estimate within ±1% of 46.875 MHz using nominal 59.94 Hz VI cadence; on PAL use nominal 50 Hz. The capture will report raw Count ticks over 120 observed `VI_V_CURRENT` rollovers. This ±1% is a consistency prediction against nominal region timing, not an SI-traceable clock accuracy claim.

## Reading the 3.77-tick and 80.6-ns figures

The source code and manifests count one 32-bit access per operation. At the nominal 46.875 MHz Count rate, 3.77 ticks/access converts to 80.43 ns/access. The historical geometry note’s 80.6 ns/access converts back to 3.778 ticks/access. A matched result near both values means the row-conflict deltas agree; the old cross-benchmark difference was mostly an absolute-loop/window offset, not a different row penalty.

If the matched raw effect is near 3.77 ticks/access but the VI-based Count estimate makes the corresponding time materially different from 80.6 ns, treat the nominal Count-to-seconds conversion as inaccurate for that console/run. If the calibrated time is near 80.6 ns but the matched raw difference is materially different from 3.77 ticks, the change lies in the access/kernel/window domain or the old measurements are not transportable to this matched kernel. If both differ, leave the discrepancy open and check address mapping, access order, cache state, and boot timing before proposing a hardware explanation. No outcome authorizes a timing-register change.

## Repetition count and precision

Use exactly seven repetitions for each of the twelve target rows. Within each repetition, randomize the twelve case rows and randomize each target/null order. Do not add repetitions after seeing a result under this preregistration.

For a planning bound, the existing seven-repetition records give target raw-tick coefficients of variation from 0.018% to 0.085% for the listed stock/geometry same-row and conflict windows. The hottest observed paired-control coefficient is 0.324% for the geometry hot-pair null; combining that with the stock same-row spread and subtracting the stock null gives a conservative independent-error estimate of about 0.103% CV for adjusted same-row cost. The geometry 2 KiB conflict adjusted-cost estimate is about 0.053% CV. These are summaries of seven observations, not stable tail or distribution estimates.

Using the conservative 0.103% CV and a normal iid two-sample approximation, the usual two-sided 5% / 80% formula `n = 2 * ((1.96 + 0.84) * CV / effect)^2` gives `n ≈ 0.0067` per condition for a 5% effect and `n ≈ 0.00042` for a 20% effect. Those sub-one arithmetic results mean the proposed effects are far above the observed spread; they are not usable sample counts. The meaningful operational minimum remains seven per condition because variance cannot be estimated robustly from one or two observations, and the historical sample size is seven. Under the observed-spread approximation, seven should distinguish 5% and 20% changes if the repeated-window noise remains similar; it does not guarantee inferential power, characterize tails, or resolve effects near 1%.

## Stop rule

The Lead stops the capture immediately on a data digest/status failure, Count timeout, missing VI edge, failed calibration, unexpected static RI or PI timing readback change, or an incomplete raw capture. Preserve the failed raw artifacts and ROM/readback hashes in the private capture directory. Do not retry a failing capture under this preregistration. A valid capture runs exactly seven repetitions and is verified offline before interpretation. No RDRAM timing fields, PI/Pak timing fields, RI registers, firmware, or power state may be written or changed.

The task worker performs no console, SC64, upload, lock, GPU, training, or teacher-scoring action. The Lead owns any later hardware session.
