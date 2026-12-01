# Tensor64 retrospective and agent/tool audit (SCO-335)

Scope: the October 10–31 program record (decision ledger, Paperclip issues and run records, SCO-334 salvage), the six SCO-335 review sessions and live state on 2026-10-31. Evidence classes as in the adjudication. Hidden model reasoning is not assumed accessible. Only persisted visible reasoning parts and tool calls were counted.

## What genuinely advanced

| Period | Advance | Class |
|---|---|---|
| 10-14–10-16 | Trained L110 + Engram v2 runs on the console: 433.4 ms/token, 6.89 MiB, tokens host-matched; SOL5 decoder accepted at 439.8 ms | PHYS |
| 10-19–10-22 | Production INT4 GEMV 120–129 MMAC/s; PI fast timing 19.46 MB/s (×1.31); real SD Engram; CDB3 at 835.50 ms/token (1.197 tok/s); router nearly free in PI fence waits; event simulator held-out within 0.25% | PHYS/SIM |
| 10-21–10-24 | Training ladder: MoE beats dense at 3B (one seed); NorMuon confirmed (two seeds); KD helps at 50M (two seeds) | HOST-GPU |
| 10-29 | 16K CE and partial-KD champion students trained to 200M positions (SCO-165) | HOST-GPU |
| 10-29–10-31 | Q6 multi-position correctness root-caused and fixed (256/256 samples); 16K tokenizer transplant parity; healing v2 pilot (bounded row drift) | PHYS/HOST |

## What stalled

1. **Teacher path blocked by host-wide GPU exclusivity.** SCO-301, 309, 295 and 302 have been blocked since 10-30, waiting for GPU2 (3090) to clear of WRX Lead models. Both 4090s were idle at 18:10Z and again at 02:46Z on 11-01, when GPU2 was running a DeepSeek long-context benchmark. The owner's wording requires host-wide exclusivity for the teacher run. The global rule text allows "WRX80 per-GPU sets". This conflict needs one owner decision (see the question below).
2. **Prepared but never executed.** SCO-228 prepared the paired 16K CE/KD evaluation and closed *done*. Nobody ran it, so the program has two finished students and no quality number.
3. **Negative verdict left unowned.** SCO-173 (N1) closed *done* with "parity FAILS, ABI MISSING". No successor owned the fix, so 16K text on the console has had no path.
4. **Paused owner.** The Tensor64 Lead was paused at 18:33Z (subscription OAuth expired) while assigned SCO-292, SCO-303 and SCO-335. Those slices could not progress.

## What was duplicated

Architecture review rounds repeated on progressively narrower packets: W4 (10-19/20), W6 (10-20), Sol/Astra (10-29), salvage (10-31) and six SCO-335 Stage A reviews (10-31). The latest round re-proposed work that was already complete: a physical full-token harness, N1, a CE quality floor. Under the owner's rule, a repeat is an incident. Root cause: packet construction pulled from the SCO-157 audit and the SCO-303 ledger and trimmed the ledger's measured decoders (Sol's E9 line among them).

## Misleading completion signals

| Signal | Reality |
|---|---|
| SCO-124 done "Launch CE control" | Admission only; the run happened later under SCO-167/165 |
| SCO-173–180 (N1–N8) done | Audits completed. N1 verdict negative; N2 timing INDETERMINATE; N8 harness only. "done" ≠ solved |
| SCO-228 done | Evaluation prepared, never run |
| SCO-174 closed done after HTTP 422 on in_review | Lifecycle workaround, not acceptance |
| "Strict fit FAIL" treated as a hard limit | Strict is SOL5's measured high-water; the owner approved a stretch tier |
| Packet: "upload permission denied, no timing point" | Fixed at 18:02–18:04Z (debugger launched before upload) before the packet froze at 18:16Z |
| Logged 16K NLL 3.9248 vs 3.9346 | Three byte-identical validation arrays; not a quality result |

Run reliability in the salvage window (10-29 01:00Z to 10-30 16:00Z, 12 Tensor64 issue threads): 50 runs, 28 succeeded, 14 interrupted, 8 failed (44% non-success; SCO-334 `runs_window.json`).

## Open-model visible-trace and tool-call audit

Counts come from the persisted OpenCode session exports (private, mode 0600, read in place). Only counts were extracted. Lines with arithmetic = reasoning lines containing a number-operator-number pattern.

| Session | Tools allowed | Tool calls made | Reasoning chars | On arithmetic lines | Explicit `a op b = c` | Output-cap events | Errors |
|---|---|---|---|---|---|---|---|
| DeepSeek V4.1 Maya-S Max | read, **bash allow** | 1 read, 0 bash | 67,170 | **43%** (29,168) | 49 | 2× `length` at 8,192; first segment was all reasoning | 2 rate-limit, 2 aborted |
| GLM Maya-L xhigh | read, shell | 1 read, 1 shell (`shasum` only) | 35,931 | **35%** (12,420) | 4 | 1× `length` at 8,192, all reasoning | — |
| GLM Maya-L low | read, shell | 1 read | 220 | — | — | none | — |

**Findings**

- **Reachability is not the gap; instruction design and output caps are.** `python3`, `bc`, `awk` and `jq` are reachable from both open-model harnesses (Mac-side shell) and from every Codex Tensor64 agent (`dangerouslyBypassApprovalsAndSandbox`). The harness AGENTS.md said "You may read ONLY EVIDENCE_PACKET_v1.md… No tool… mutations", which the models read as "use no tools".
- **Arithmetic in reasoning displaced answer tokens.** DeepSeek's first 8,192-token segment was entirely reasoning and needed a stitched continuation.
- **Errors that a calculator or a source check would have caught survived** in DeepSeek (172.6× tile undercount), Argon (Alt B weights 2–3× low) and GLM-xhigh (wrong residual; falsely claimed the packet lacked 248,320).
- **Owner observation confirmed for DeepSeek and GLM-xhigh.** Large shares of visible reasoning were arithmetic, while a calculator was reachable but unused.
- **Qwen Quality** (OpenCode, Mac) has no project-local permission override, so OpenCode defaults apply. It had no Tensor64 review session in scope; its tool behavior is measured in SCO-341.

**Intervention built and tested.** `tools/t64calc` (Go, Tensor64 commit `d22669a9`) provides unit-explicit PI time, required rate, decoder MACs, RSP time, tiles, expert union and an RDRAM ledger against physical/strict/stretch tiers. Its constants are pinned to ledger lines with their evidence class. Six tests pass, including regressions for the three reviewer arithmetic errors. Whether it improves verified decisions per unit of model work is measured in SCO-341, not assumed.

## Root causes, corrective actions and follow-up

| Root cause | Corrective action (applied or owned) | Owner | Issue | Measurable acceptance |
|---|---|---|---|---|
| Review packets drop the ledger's PHYS results | Any future Tensor64 review packet includes a "measured decoders and fit" section extracted from MEASURED-PHYS ledger rows. No new review round until the SCO-339 and SCO-303 gates report | Tensor64 Runtime (packet builder); owner for new rounds | SCO-335 (rule recorded) | Next packet cites L47/L352/L385/L231 or their successors |
| Prepared work closes as done without execution | Execute SCO-228's evaluation | Tensor64 Training | SCO-339 | BPB and text published |
| Negative verdicts closed without a successor | Own SCO-173's fix | Tensor64 Runtime | SCO-340 | Reproducer suite passes; greedy tokens identical |
| Host-wide GPU exclusivity idles 4090s | One owner decision on WRX per-GPU concurrency for teacher runs | Owner | SCO-301 | Decision recorded; teacher run admitted or explicitly deferred |
| Paused owner holds slices | SCO-292/303 → Runtime; SCO-335 → owner | (applied) | — | Runtime runs started 02:57Z |
| Arithmetic in reasoning; tools unused | Calculator plus harness wording A/B | Model Research | SCO-341 | ≥2/8 accuracy gain or ≥25% token cut; adopt or retire |
| Output cap consumed by reasoning | Raise to 16K or enable compaction in review harness templates | Model Research | SCO-341 | No reasoning-only truncation in the A/B arm |

**Follow-up review milestones:** 2026-11-07 (7-day gates G1–G3 in the plan), 2026-11-14 (SCO-341 verdict and 30-day checkpoint).

## Still-unrecovered evidence

Native Astra role attribution remains incomplete: 1,421 strings stay unattributed (SCO-334). Original receipt.json for the A2 3B pair is absent; shadow receipts were reconstructed (L393). The GPT-6 Stage A runtime identity is unverified. No hidden reasoning was accessed.
