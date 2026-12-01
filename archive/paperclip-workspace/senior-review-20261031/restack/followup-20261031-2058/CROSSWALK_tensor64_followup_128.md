# Tensor64 128-issue complete follow-up crosswalk

Generated UTC: `2026-11-01T04:14:01.573567+00:00`. Before snapshot precedes 2026-11-01 04:04Z recovery operations; after snapshot is current at generation. Source: authenticated `pc issue list --project-id` on Mac Pro.

**Coverage: 128 before, 128 after; no missing/added issue IDs during the follow-up.** Status counts before `{'blocked': 9, 'cancelled': 19, 'done': 97, 'in_progress': 1, 'in_review': 2}`, after `{'blocked': 7, 'cancelled': 19, 'done': 98, 'in_progress': 1, 'in_review': 3}`. Changed issue IDs: SCO-303, SCO-342.

The original pre-restack 125→127 migration, and its blocker-edge inventory, remain in the unchanged SCO-335 `senior-restack-crosswalk-v1` and local `restack/CROSSWALK_tensor64_restack_20261031.json`. Historic blocker edges in the JSON are labeled **v1-derived, not a current live re-query**. This table compares the 128-issue live snapshot before the follow-up to the live snapshot after it. No issue was deleted or newly created.

| Issue | Title | Goal | Status before → after | Priority before → after | Owner before → after |
|---|---|---|---|---|---|
| [SCO-14](https://Scotts-Mac-Pro.local/SCO/issues/SCO-14) | Establish the Tensor64 program baseline and next evidence-driv | unknown | done → done | medium → medium | Tensor64 Lead → Tensor64 Lead |
| [SCO-15](https://Scotts-Mac-Pro.local/SCO/issues/SCO-15) | Audit Tensor64 split-disjointness and teacher alignment eviden | unknown | done → done | medium → medium | Tensor64 Training → Tensor64 Training |
| [SCO-16](https://Scotts-Mac-Pro.local/SCO/issues/SCO-16) | Reconcile N64 runtime builds with physical console correctness | unknown | done → done | medium → medium | Tensor64 Runtime → Tensor64 Runtime |
| [SCO-17](https://Scotts-Mac-Pro.local/SCO/issues/SCO-17) | Independently audit the Tensor64 review boundary and outstandi | unknown | done → done | medium → medium | Evidence Reviewer → Evidence Reviewer |
| [SCO-23](https://Scotts-Mac-Pro.local/SCO/issues/SCO-23) | Prove a safe next Tensor64 tiny-LM step on host or simulator | N64 convention demo | done → done | high → high | Tensor64 Lead → Tensor64 Lead |
| [SCO-24](https://Scotts-Mac-Pro.local/SCO/issues/SCO-24) | Implement fail-closed Tensor64 split and tokenizer proof check | Convention education and teacher data | done → done | high → high | Tensor64 Training → Tensor64 Training |
| [SCO-25](https://Scotts-Mac-Pro.local/SCO/issues/SCO-25) | Diagnose Tensor64 Q6 A/S failures with host trace validation | N64 convention demo | done → done | high → high | Tensor64 Runtime → Tensor64 Runtime |
| [SCO-26](https://Scotts-Mac-Pro.local/SCO/issues/SCO-26) | Independently reproduce Tensor64 proof limits and validate cla | N64 research knowledge | done → done | high → high | Evidence Reviewer → Evidence Reviewer |
| [SCO-35](https://Scotts-Mac-Pro.local/SCO/issues/SCO-35) | Implement reproducible Tensor64 teacher and target-tokenizer c | Convention education and teacher data | done → done | high → high | Tensor64 Training → Tensor64 Training |
| [SCO-36](https://Scotts-Mac-Pro.local/SCO/issues/SCO-36) | Build and validate host Q6 trace replay against independent sc | N64 convention demo | done → done | high → high | Tensor64 Runtime → Tensor64 Runtime |
| [SCO-37](https://Scotts-Mac-Pro.local/SCO/issues/SCO-37) | Adversarially review and reproduce Tensor64 split integrity ch | N64 research knowledge | done → done | high → high | Evidence Reviewer → Evidence Reviewer |
| [SCO-38](https://Scotts-Mac-Pro.local/SCO/issues/SCO-38) | Implement exact Tensor64 strict-RDRAM budget and candidate fit | N64 convention demo | done → done | high → high | Tensor64 Lead → Tensor64 Lead |
| [SCO-42](https://Scotts-Mac-Pro.local/SCO/issues/SCO-42) | Run the Lightning production tokenizer preflight and authorize | Convention education and teacher data | done → done | high → high | Tensor64 Training → Tensor64 Training |
| [SCO-43](https://Scotts-Mac-Pro.local/SCO/issues/SCO-43) | Independently reproduce Q6 stride fix and DMEM replay boundari | N64 research knowledge | done → done | high → high | Evidence Reviewer → Evidence Reviewer |
| [SCO-45](https://Scotts-Mac-Pro.local/SCO/issues/SCO-45) | Resolve the 256-token candidate memory mismatch from existing  | N64 convention demo | done → done | high → high | Tensor64 Lead → Tensor64 Lead |
| [SCO-52](https://Scotts-Mac-Pro.local/SCO/issues/SCO-52) | Run production Global-mass tokenizer proof using the recovered | Convention education and teacher data | done → done | high → high | Tensor64 Training → Tensor64 Training |
| [SCO-53](https://Scotts-Mac-Pro.local/SCO/issues/SCO-53) | Test whether the existing simulator can execute the Q6 trace k | N64 convention demo | done → done | high → high | Tensor64 Runtime → Tensor64 Runtime |
| [SCO-55](https://Scotts-Mac-Pro.local/SCO/issues/SCO-55) | Resolve the actual candidate footprint with an existing metada | N64 convention demo | done → done | high → high | Tensor64 Lead → Tensor64 Lead |
| [SCO-56](https://Scotts-Mac-Pro.local/SCO/issues/SCO-56) | Assess Tensor64 console, RDRAM, and model progress | N64 convention demo | done → done | medium → medium | Tensor64 Lead → Tensor64 Lead |
| [SCO-59](https://Scotts-Mac-Pro.local/SCO/issues/SCO-59) | Remove tokenizer proof import shim and harden production P1 va | Convention education and teacher data | done → done | high → high | Tensor64 Training → Tensor64 Training |
| [SCO-60](https://Scotts-Mac-Pro.local/SCO/issues/SCO-60) | Authenticate split artifacts and reject ambiguous membership e | N64 research knowledge | done → done | high → high | Evidence Reviewer → Evidence Reviewer |
| [SCO-64](https://Scotts-Mac-Pro.local/SCO/issues/SCO-64) | Close Q6 replay completeness gaps and export acquisition-bound | N64 convention demo | done → done | high → high | Tensor64 Runtime → Tensor64 Runtime |
| [SCO-65](https://Scotts-Mac-Pro.local/SCO/issues/SCO-65) | Independently verify production P1 tokenizer binding and Torch | N64 research knowledge | done → done | high → high | Evidence Reviewer → Evidence Reviewer |
| [SCO-66](https://Scotts-Mac-Pro.local/SCO/issues/SCO-66) | Run repaired Pak RDRAM 4-to-2 candidate after Q6 runtime clear | N64 convention demo | done → done | high → high | Tensor64 Runtime → Tensor64 Runtime |
| [SCO-67](https://Scotts-Mac-Pro.local/SCO/issues/SCO-67) | Restore isolated WRX training runtime and start the next usefu | Convention education and teacher data | done → done | high → high | Tensor64 Training → Tensor64 Training |
| [SCO-68](https://Scotts-Mac-Pro.local/SCO/issues/SCO-68) | Bind P1 proof to rebuilt tokenizer mapping and reject rehashed | N64 research knowledge | done → done | high → high | Evidence Reviewer → Evidence Reviewer |
| [SCO-69](https://Scotts-Mac-Pro.local/SCO/issues/SCO-69) | Independently challenge split-checker artifact authentication  | N64 research knowledge | done → done | high → high | fd3ce8f5 → fd3ce8f5 |
| [SCO-70](https://Scotts-Mac-Pro.local/SCO/issues/SCO-70) | Build strict host verifier for production-Q6 DMEM trace acquis | N64 convention demo | done → done | high → high | Tensor64 Runtime → Tensor64 Runtime |
| [SCO-71](https://Scotts-Mac-Pro.local/SCO/issues/SCO-71) | Collect the completed Tensor64 Pro architecture follow-up | N64 convention demo | done → done | medium → medium | 17f1316b → 17f1316b |
| [SCO-73](https://Scotts-Mac-Pro.local/SCO/issues/SCO-73) | Independently verify the rebuilt production P1 mapping against | N64 research knowledge | done → done | high → high | Tensor64 Runtime → Tensor64 Runtime |
| [SCO-74](https://Scotts-Mac-Pro.local/SCO/issues/SCO-74) | Remove caller receipt paths from split-checker CLI failures | N64 research knowledge | done → done | high → high | fd3ce8f5 → fd3ce8f5 |
| [SCO-80](https://Scotts-Mac-Pro.local/SCO/issues/SCO-80) | Exhaustively measure the physical N64 RDRAM performance fronti | N64 execution and simulation | cancelled → cancelled | high → high | Tensor64 Lead → Tensor64 Lead |
| [SCO-89](https://Scotts-Mac-Pro.local/SCO/issues/SCO-89) | Reduce Ceremony and Report Tensor64 Priorities | N64 convention demo | done → done | medium → medium | Tensor64 Training → Tensor64 Training |
| [SCO-92](https://Scotts-Mac-Pro.local/SCO/issues/SCO-92) | Assess LFM2.5 24B alongside Lightning | N64 convention demo | done → done | medium → medium | Tensor64 Lead → Tensor64 Lead |
| [SCO-93](https://Scotts-Mac-Pro.local/SCO/issues/SCO-93) | Recover NVIDIA Lightning Dataset Access History | N64 convention demo | done → done | medium → medium | Tensor64 Training → Tensor64 Training |
| [SCO-94](https://Scotts-Mac-Pro.local/SCO/issues/SCO-94) | Report Codex remote-control rollout status and owner | N64 convention demo | done → done | medium → medium | 4e724083 → 4e724083 |
| [SCO-109](https://Scotts-Mac-Pro.local/SCO/issues/SCO-109) | Retire duplicate Tensor64 research dispatch umbrella after han | N64 convention demo | cancelled → cancelled | medium → medium | Tensor64 Lead → Tensor64 Lead |
| [SCO-127](https://Scotts-Mac-Pro.local/SCO/issues/SCO-127) | Deliver a coherent, accurate N64 convention-demo language mode | N64 convention demo | cancelled → cancelled | medium → medium | Tensor64 Lead → Tensor64 Lead |
| [SCO-131](https://Scotts-Mac-Pro.local/SCO/issues/SCO-131) | Q6: root-cause the physical A/S arithmetic failure from the tw | unknown | done → done | high → high | Tensor64 Data → Tensor64 Data |
| [SCO-132](https://Scotts-Mac-Pro.local/SCO/issues/SCO-132) | RDRAM boundary: build the read-only state-stability mode and p | unknown | cancelled → cancelled | high → high | Tensor64 Data → Tensor64 Data |
| [SCO-133](https://Scotts-Mac-Pro.local/SCO/issues/SCO-133) | Strict RDRAM tier: candidate-pinned exporter manifest, linker- | unknown | done → done | medium → medium | Model Research → Model Research |
| [SCO-136](https://Scotts-Mac-Pro.local/SCO/issues/SCO-136) | Conserve remaining Codex allowance and preserve WRX admission  | N64 convention demo | done → done | critical → critical | 4e724083 → 4e724083 |
| [SCO-138](https://Scotts-Mac-Pro.local/SCO/issues/SCO-138) | Fix runner skill argv overflow and prove a 55-skill launch | N64 convention demo | done → done | critical → critical | 95ab204c → 95ab204c |
| [SCO-139](https://Scotts-Mac-Pro.local/SCO/issues/SCO-139) | Produce reproducible LFM2.5 teacher-target shards under safe W | Convention education and teacher data | cancelled → cancelled | critical → critical | Tensor64 Data → Tensor64 Data |
| [SCO-140](https://Scotts-Mac-Pro.local/SCO/issues/SCO-140) | Distillation-first student arm: KD trainer glue, matched pair, | N64 convention demo | done → done | critical → critical | Tensor64 Lead → Tensor64 Lead |
| [SCO-141](https://Scotts-Mac-Pro.local/SCO/issues/SCO-141) | Research: how to train the MoE, Engram tables and looped recur | N64 convention demo | done → done | high → high | Model Research → Model Research |
| [SCO-142](https://Scotts-Mac-Pro.local/SCO/issues/SCO-142) | Research: Mamba2 and hybrid-SSM students in the Tensor64 conce | N64 convention demo | done → done | high → high | Model Research → Model Research |
| [SCO-143](https://Scotts-Mac-Pro.local/SCO/issues/SCO-143) | Research: text-diffusion / block-diffusion students in the Ten | N64 convention demo | done → done | high → high | 4e724083 → 4e724083 |
| [SCO-144](https://Scotts-Mac-Pro.local/SCO/issues/SCO-144) | Research: cross-tokenizer distillation from LFM2.5 (125K vocab | N64 convention demo | done → done | high → high | Model Research → Model Research |
| [SCO-145](https://Scotts-Mac-Pro.local/SCO/issues/SCO-145) | Finalize primary-source VR4300 and RSP pipeline rules for Tick | N64 execution and simulation | cancelled → cancelled | high → high | unassigned → unassigned |
| [SCO-146](https://Scotts-Mac-Pro.local/SCO/issues/SCO-146) | Calibrate Tick CPU/RSP pipeline model against held-out physica | N64 execution and simulation | cancelled → cancelled | high → high | unassigned → unassigned |
| [SCO-147](https://Scotts-Mac-Pro.local/SCO/issues/SCO-147) | Repository organization and cleanup: inventory and proposal (r | N64 convention demo | done → done | medium → medium | 48dd89eb → 48dd89eb |
| [SCO-150](https://Scotts-Mac-Pro.local/SCO/issues/SCO-150) | Correct canonical Tensor64 standing instruction conflicts | N64 convention demo | done → done | high → high | Tensor64 Training → Tensor64 Training |
| [SCO-154](https://Scotts-Mac-Pro.local/SCO/issues/SCO-154) | RDRAM: matched row-hit/row-conflict kernel and Count-clock cal | N64 convention demo | done → done | high → high | 48dd89eb → 48dd89eb |
| [SCO-155](https://Scotts-Mac-Pro.local/SCO/issues/SCO-155) | Interim for SCO-113 (ChatGPT Web blocked): integrated PI/RDRAM | N64 convention demo | done → done | high → high | Model Research → Model Research |
| [SCO-156](https://Scotts-Mac-Pro.local/SCO/issues/SCO-156) | Research: competing explanations for the no-gain RDRAM RAS-tim | N64 convention demo | done → done | high → high | Model Research → Model Research |
| [SCO-157](https://Scotts-Mac-Pro.local/SCO/issues/SCO-157) | Whole-project critical-path audit to the 1 token/s on stock N6 | N64 convention demo | done → done | high → high | 48dd89eb → 48dd89eb |
| [SCO-160](https://Scotts-Mac-Pro.local/SCO/issues/SCO-160) | Verify native Mac Pro and WRX SSH access after connectivity re | N64 convention demo | done → done | critical → critical | Tensor64 Training → Tensor64 Training |
| [SCO-161](https://Scotts-Mac-Pro.local/SCO/issues/SCO-161) | Make Mac Pro / WRX execution self-service; coordinate Tensor64 | N64 convention demo | done → done | critical → critical | adac5cde → adac5cde |
| [SCO-163](https://Scotts-Mac-Pro.local/SCO/issues/SCO-163) | Qualify one bounded Runpod Tensor64 experiment under existing  | Convention education and teacher data | cancelled → cancelled | critical → critical | Tensor64 Training → Tensor64 Training |
| [SCO-164](https://Scotts-Mac-Pro.local/SCO/issues/SCO-164) | RDRAM boundary state-stability ROM and preregistered analysis  | N64 convention demo | done → done | high → high | Tensor64 Data → Tensor64 Data |
| [SCO-165](https://Scotts-Mac-Pro.local/SCO/issues/SCO-165) | Launch pinned KD student from first qualified partial targets; | N64 convention demo | done → done | critical → critical | Tensor64 Training → Tensor64 Training |
| [SCO-167](https://Scotts-Mac-Pro.local/SCO/issues/SCO-167) | CE-control seed 1996 launch (continuation of SCO-124): export  | N64 convention demo | done → done | critical → critical | Tensor64 Training → Tensor64 Training |
| [SCO-168](https://Scotts-Mac-Pro.local/SCO/issues/SCO-168) | Q6 integrated PI/SP/RSP overlap probe: host build, verifier, p | N64 convention demo | done → done | high → high | Tensor64 Data → Tensor64 Data |
| [SCO-170](https://Scotts-Mac-Pro.local/SCO/issues/SCO-170) | Review unresolved RDRAM no-gain hypotheses in one authorized P | N64 execution and simulation | cancelled → cancelled | medium → medium | 17f1316b → 17f1316b |
| [SCO-171](https://Scotts-Mac-Pro.local/SCO/issues/SCO-171) | Pro: MoE / Engram / looped-core training and first matched dis | N64 convention demo | cancelled → cancelled | high → high | 17f1316b → 17f1316b |
| [SCO-172](https://Scotts-Mac-Pro.local/SCO/issues/SCO-172) | Verify accessible N64 research skills and current Tensor64 wik | N64 research knowledge | cancelled → cancelled | medium → medium | Tensor64 Lead → Tensor64 Lead |
| [SCO-173](https://Scotts-Mac-Pro.local/SCO/issues/SCO-173) | N1 — Validate the complete student's packed numerical ABI and  | N64 convention demo | done → done | high → high | Tensor64 Lead → Tensor64 Lead |
| [SCO-174](https://Scotts-Mac-Pro.local/SCO/issues/SCO-174) | N2 — Build a complete candidate shadow-decoder schedule and ex | N64 convention demo | done → done | high → high | Tensor64 Runtime → Tensor64 Runtime |
| [SCO-175](https://Scotts-Mac-Pro.local/SCO/issues/SCO-175) | N3 — Replay real Engram-v2 sector traces with finite buffers a | N64 convention demo | done → done | medium → medium | Tensor64 Runtime → Tensor64 Runtime |
| [SCO-176](https://Scotts-Mac-Pro.local/SCO/issues/SCO-176) | N4 — Prove causal state commit/rollback and 256-context rollov | N64 convention demo | done → done | high → high | 48dd89eb → 48dd89eb |
| [SCO-177](https://Scotts-Mac-Pro.local/SCO/issues/SCO-177) | N5 — Measure acceptance, expert-union traffic and route deadli | N64 convention demo | done → done | medium → medium | Tensor64 Lead → Tensor64 Lead |
| [SCO-178](https://Scotts-Mac-Pro.local/SCO/issues/SCO-178) | N6 — Validate the complete cartridge/SD asset map and eliminat | N64 convention demo | done → done | high → high | 48dd89eb → 48dd89eb |
| [SCO-179](https://Scotts-Mac-Pro.local/SCO/issues/SCO-179) | N7 — Test certified block skipping for the exact 16K rank-128  | N64 convention demo | done → done | medium → medium | Tensor64 Lead → Tensor64 Lead |
| [SCO-180](https://Scotts-Mac-Pro.local/SCO/issues/SCO-180) | N8 — Build a sustained visible-generation acceptance harness t | N64 convention demo | done → done | medium → medium | 48dd89eb → 48dd89eb |
| [SCO-181](https://Scotts-Mac-Pro.local/SCO/issues/SCO-181) | Resolve 16K student tokenizer distillation tradeoff with sourc | Matched student quality and memory fit | cancelled → cancelled | medium → medium | 17f1316b → 17f1316b |
| [SCO-182](https://Scotts-Mac-Pro.local/SCO/issues/SCO-182) | Repository organization step 1-3: refresh inventory, write doc | N64 convention demo | done → done | medium → medium | 48dd89eb → 48dd89eb |
| [SCO-188](https://Scotts-Mac-Pro.local/SCO/issues/SCO-188) | RDRAM matrix ROM: ignore the documented dynamic bits (MODE CC  | N64 convention demo | done → done | high → high | Tensor64 Data → Tensor64 Data |
| [SCO-189](https://Scotts-Mac-Pro.local/SCO/issues/SCO-189) | Row-pair probe: make the strict runner accept the SCO-154 rece | N64 convention demo | done → done | high → high | 48dd89eb → 48dd89eb |
| [SCO-190](https://Scotts-Mac-Pro.local/SCO/issues/SCO-190) | Tick: blind-score the frozen M-case predictions on the accepte | N64 convention demo | done → done | high → high | Model Research → Model Research |
| [SCO-191](https://Scotts-Mac-Pro.local/SCO/issues/SCO-191) | Tick: RSP dual-issue and hazard identification ROM with frozen | N64 convention demo | done → done | high → high | Tensor64 Data → Tensor64 Data |
| [SCO-192](https://Scotts-Mac-Pro.local/SCO/issues/SCO-192) | LFM2.5 teacher: fall back to 8B Base quant if 24B can't adapt  | N64 convention demo | done → done | medium → medium | Tensor64 Lead → Tensor64 Lead |
| [SCO-193](https://Scotts-Mac-Pro.local/SCO/issues/SCO-193) | Mamba2: e=1 hybrid phase-0 byte and time ledger against the st | N64 convention demo | done → done | high → high | Model Research → Model Research |
| [SCO-194](https://Scotts-Mac-Pro.local/SCO/issues/SCO-194) | Text diffusion: cartridge/RDRAM/DMEM accounting audit and brea | N64 convention demo | done → done | high → high | Tensor64 Lead → Tensor64 Lead |
| [SCO-196](https://Scotts-Mac-Pro.local/SCO/issues/SCO-196) | Preserve unresolved MoE/Engram design decision and uncertain P | Matched student quality and memory fit | cancelled → cancelled | high → high | 17f1316b → 17f1316b |
| [SCO-211](https://Scotts-Mac-Pro.local/SCO/issues/SCO-211) | Tick: score the CPU-pipeline and vector-unit pairing captures  | N64 convention demo | done → done | high → high | Model Research → Model Research |
| [SCO-212](https://Scotts-Mac-Pro.local/SCO/issues/SCO-212) | Q6 overlap pilot: runner support, pre-registered state compara | N64 convention demo | done → done | high → high | 48dd89eb → 48dd89eb |
| [SCO-213](https://Scotts-Mac-Pro.local/SCO/issues/SCO-213) | Student CPU interpreter: Run 1 (manifest reader) and Run 2 (nu | N64 convention demo | done → done | high → high | Tensor64 Runtime → Tensor64 Runtime |
| [SCO-214](https://Scotts-Mac-Pro.local/SCO/issues/SCO-214) | Identify tasks to dispatch to Gemini Flash High or Argon | N64 convention demo | done → done | medium → medium | Tensor64 Lead → Tensor64 Lead |
| [SCO-215](https://Scotts-Mac-Pro.local/SCO/issues/SCO-215) | Student CPU interpreter: Run 3 (resident graph: embedding, nor | N64 convention demo | done → done | high → high | 48dd89eb → 48dd89eb |
| [SCO-219](https://Scotts-Mac-Pro.local/SCO/issues/SCO-219) | KD trainer: exact (numerics-neutral) position-chunked head and | N64 convention demo | done → done | high → high | 48dd89eb → 48dd89eb |
| [SCO-220](https://Scotts-Mac-Pro.local/SCO/issues/SCO-220) | Q6 kernel: where do the 8,626 ticks per position-block go, and | N64 convention demo | done → done | high → high | 48dd89eb → 48dd89eb |
| [SCO-222](https://Scotts-Mac-Pro.local/SCO/issues/SCO-222) | RDRAM ladder: host-build Pak slow-control and RI_REFRESH singl | N64 convention demo | done → done | high → high | Tensor64 Runtime → Tensor64 Runtime |
| [SCO-223](https://Scotts-Mac-Pro.local/SCO/issues/SCO-223) | Q6 kernel: decoded-weight reuse across positions, host build a | N64 convention demo | done → done | high → high | 48dd89eb → 48dd89eb |
| [SCO-225](https://Scotts-Mac-Pro.local/SCO/issues/SCO-225) | Ladder-effect probe: build the one-boot program that tests whe | N64 convention demo | done → done | high → high | 48dd89eb → 48dd89eb |
| [SCO-226](https://Scotts-Mac-Pro.local/SCO/issues/SCO-226) | Obtain one browser-safe Pro decision on strict RDRAM model-fit | Matched student quality and memory fit | cancelled → cancelled | high → high | 17f1316b → 17f1316b |
| [SCO-228](https://Scotts-Mac-Pro.local/SCO/issues/SCO-228) | Prepare the GPU1 evaluation job for the finished distillation  | N64 convention demo | done → done | critical → critical | 48dd89eb → 48dd89eb |
| [SCO-232](https://Scotts-Mac-Pro.local/SCO/issues/SCO-232) | Larger held-out train-only validation panel and CPU checkpoint | N64 convention demo | done → done | high → high | Tensor64 Lead → Tensor64 Lead |
| [SCO-248](https://Scotts-Mac-Pro.local/SCO/issues/SCO-248) | SCO-225 v2: mask the dynamic ref_row and MODE current-control  | N64 convention demo | done → done | high → high | 48dd89eb → 48dd89eb |
| [SCO-254](https://Scotts-Mac-Pro.local/SCO/issues/SCO-254) | SCO-80 source-backed N64 RDRAM and PI evidence index for Gemin | N64 convention demo | done → done | medium → medium | 3f5e3c33 → 3f5e3c33 |
| [SCO-255](https://Scotts-Mac-Pro.local/SCO/issues/SCO-255) | SCO-139 LFM2.5 distillation data readiness and UNCLEAN residua | N64 convention demo | done → done | medium → medium | d1f9eb01 → d1f9eb01 |
| [SCO-256](https://Scotts-Mac-Pro.local/SCO/issues/SCO-256) | Resolve source-backed matched architecture critique for N64 st | Matched student quality and memory fit | cancelled → cancelled | medium → medium | a49db790 → a49db790 |
| [SCO-260](https://Scotts-Mac-Pro.local/SCO/issues/SCO-260) | Restore RunPod channel and verify existing connected-account b | N64 convention demo | done → done | high → high | 8d6f48da → 8d6f48da |
| [SCO-263](https://Scotts-Mac-Pro.local/SCO/issues/SCO-263) | Luna Low codex_local 59-skill launch acceptance | N64 convention demo | done → done | low → low | e8259311 → e8259311 |
| [SCO-265](https://Scotts-Mac-Pro.local/SCO/issues/SCO-265) | Benchmark professionally quantized LFM2.5 8B/24B Base teacher  | N64 convention demo | done → done | high → high | Tensor64 Data → Tensor64 Data |
| [SCO-266](https://Scotts-Mac-Pro.local/SCO/issues/SCO-266) | Test LFM2.5 Base 16K teacher adaptation with exact provenance | Convention education and teacher data | cancelled → cancelled | high → high | Tensor64 Training → Tensor64 Training |
| [SCO-267](https://Scotts-Mac-Pro.local/SCO/issues/SCO-267) | Implement verified LFM Base 16K tokenizer and tied embedding-r | N64 convention demo | done → done | high → high | Model Research → Model Research |
| [SCO-269](https://Scotts-Mac-Pro.local/SCO/issues/SCO-269) | WRX: resolve 4090 admission and nvlddmkm evidence for LFM Base | N64 convention demo | done → done | high → high | adac5cde → adac5cde |
| [SCO-270](https://Scotts-Mac-Pro.local/SCO/issues/SCO-270) | Provide Training-scoped read-only RunPod billing and resource  | N64 convention demo | done → done | high → high | 8d6f48da → 8d6f48da |
| [SCO-272](https://Scotts-Mac-Pro.local/SCO/issues/SCO-272) | Fix native Runner PRP 500-command journal saturation blocking  | N64 convention demo | done → done | high → high | Tensor64 Runtime → Tensor64 Runtime |
| [SCO-278](https://Scotts-Mac-Pro.local/SCO/issues/SCO-278) | Convention curriculum: record topic-focused teacher logits on  | N64 convention demo | cancelled → cancelled | high → high | Tensor64 Training → Tensor64 Training |
| [SCO-279](https://Scotts-Mac-Pro.local/SCO/issues/SCO-279) | Convention education: matched staged versus blended MoE and En | N64 convention demo | cancelled → cancelled | medium → medium | Tensor64 Training → Tensor64 Training |
| [SCO-285](https://Scotts-Mac-Pro.local/SCO/issues/SCO-285) | Measure the N64 execution frontier | N64 execution and simulation | done → done | medium → medium | Tensor64 Runtime → Tensor64 Runtime |
| [SCO-292](https://Scotts-Mac-Pro.local/SCO/issues/SCO-292) | Assemble the N64 convention demo | N64 convention demo | blocked → blocked | critical → critical | Tensor64 Runtime → Tensor64 Runtime |
| [SCO-295](https://Scotts-Mac-Pro.local/SCO/issues/SCO-295) | Produce reproducible teacher-target shards | Convention education and teacher data | blocked → blocked | low → low | Tensor64 Data → Tensor64 Data |
| [SCO-296](https://Scotts-Mac-Pro.local/SCO/issues/SCO-296) | Calibrate the N64 pipeline simulator | N64 execution and simulation | in_review → in_review | low → low | unassigned → unassigned |
| [SCO-299](https://Scotts-Mac-Pro.local/SCO/issues/SCO-299) | Reopen cloud training only on changed access | Convention education and teacher data | blocked → blocked | low → low | Tensor64 Training → Tensor64 Training |
| [SCO-300](https://Scotts-Mac-Pro.local/SCO/issues/SCO-300) | Keep N64 research instructions current | N64 research knowledge | done → done | medium → medium | e7632902 → e7632902 |
| [SCO-301](https://Scotts-Mac-Pro.local/SCO/issues/SCO-301) | Qualify the 16K teacher adaptation | Convention education and teacher data | blocked → blocked | medium → medium | Tensor64 Training → Tensor64 Training |
| [SCO-302](https://Scotts-Mac-Pro.local/SCO/issues/SCO-302) | Compare staged and blended student training | Matched student quality and memory fit | blocked → blocked | medium → medium | Tensor64 Training → Tensor64 Training |
| [SCO-303](https://Scotts-Mac-Pro.local/SCO/issues/SCO-303) | Resolve N64 memory-fit choices | Matched student quality and memory fit | blocked → in_review | high → high | Tensor64 Runtime → Tensor64 Runtime |
| [SCO-309](https://Scotts-Mac-Pro.local/SCO/issues/SCO-309) | Record convention-topic teacher targets | Convention education and teacher data | blocked → blocked | medium → medium | Tensor64 Training → Tensor64 Training |
| [SCO-330](https://Scotts-Mac-Pro.local/SCO/issues/SCO-330) | One-shot Tensor64 N64 architecture edge-case review via GPT-6  | Matched student quality and memory fit | cancelled → cancelled | high → high | 17f1316b → 17f1316b |
| [SCO-334](https://Scotts-Mac-Pro.local/SCO/issues/SCO-334) | Tensor64: salvage Astra/Sol overnight outputs and incomplete r | N64 research knowledge | done → done | high → high | Tensor64 Data → Tensor64 Data |
| [SCO-335](https://Scotts-Mac-Pro.local/SCO/issues/SCO-335) | Tensor64: phased senior architecture review from pinned eviden | Matched student quality and memory fit | in_review → in_review | high → high | unassigned → unassigned |
| [SCO-339](https://Scotts-Mac-Pro.local/SCO/issues/SCO-339) | Evaluate the finished 16K CE and KD students and publish their | Matched student quality and memory fit | in_progress → in_progress | high → high | Tensor64 Training → Tensor64 Training |
| [SCO-340](https://Scotts-Mac-Pro.local/SCO/issues/SCO-340) | Freeze packed numerical ABI v2 from the SCO-173 parity failure | N64 execution and simulation | blocked → blocked | high → high | Tensor64 Runtime → Tensor64 Runtime |
| [SCO-342](https://Scotts-Mac-Pro.local/SCO/issues/SCO-342) | Drive the Tensor64 restack to its decision gates | N64 convention demo | blocked → done | medium → high | Tensor64 Lead → Tensor64 Data |

## Modified rows and immutable source receipts

```json
{
  "summary": {
    "generated_at_utc": "2026-11-01T04:14:01.573567+00:00",
    "project_id": "3fc929dc-4663-41c9-b3b4-a5022901d135",
    "visibility": "private",
    "all_ids_preserved": true,
    "issue_count_before": 128,
    "issue_count_after": 128,
    "before_counts": {
      "blocked": 9,
      "cancelled": 19,
      "done": 97,
      "in_progress": 1,
      "in_review": 2
    },
    "after_counts": {
      "blocked": 7,
      "cancelled": 19,
      "done": 98,
      "in_progress": 1,
      "in_review": 3
    },
    "changed_issue_count": 2,
    "changed_ids": [
      "SCO-303",
      "SCO-342"
    ],
    "original_v1_crosswalk_ids": 127,
    "goals": [
      {
        "id": "a4cefbea-7428-469f-bac7-c1007433e6fb",
        "title": "N64 research knowledge"
      },
      {
        "id": "3d204f9e-540a-4525-8837-5fb8d82285a4",
        "title": "N64 convention demo"
      },
      {
        "id": "a58ce6c0-6d8f-49d9-9a8c-8b70ede4b10f",
        "title": "Convention education and teacher data"
      },
      {
        "id": "bf7cc09a-7980-48b7-adf9-faa3c9561dcb",
        "title": "N64 execution and simulation"
      },
      {
        "id": "74459cd3-9c64-4396-9053-4c170adcac77",
        "title": "Matched student quality and memory fit"
      }
    ],
    "company_issue_count_before": 342
  },
  "changes": [
    {
      "identifier": "SCO-303",
      "changes": {
        "status": {
          "before": "blocked",
          "after": "in_review"
        }
      }
    },
    {
      "identifier": "SCO-342",
      "changes": {
        "status": {
          "before": "blocked",
          "after": "done"
        },
        "priority": {
          "before": "medium",
          "after": "high"
        },
        "assigneeAgentId": {
          "before": "bddd515a-8353-4133-bd35-017c22b334f3",
          "after": "0e203cd5-d2fc-47c3-b162-0fc73d557513"
        }
      }
    }
  ]
}
```

- Baseline metadata SHA-256: `dbe6cbe20b8222154bd6f37ca7f160e5db1f8bf268d26f94818ceded49217afd`
- Follow-up metadata SHA-256: `69000cce5fac0cd9034743f61d72dafe45146bd447c2ec9b7a7ec0d4527510c5`
- Full crosswalk SHA-256: `855cbe084bef726e0283b7d15198625fae2ceca8247c3a0f93406d68a5f453c5`
- Original v1 crosswalk remains unchanged; reviewer originals and credential-bearing logs were not copied into this publication.
