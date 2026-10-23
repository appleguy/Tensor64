# Panel source corrections: implementation, memory and requirements

2026-10-22 19:09 PDT, t64-codesign, lane C. Source/recorded-evidence review only; no new physical run, training, build or numerical-model refit. Initial independent panel answers are preserved privately; these qualifications are source-checked corrections, not architecture adoption.

## Packed15 already has an implementation and build

Commit `50e54122` adds dense opt-in `X5V6_ENGRAM_ROWS12=1` and builder `--engram-rows12`, 15 entries/sector at 34-byte stride, 1,179,648/1,966,080 rows, replay and verifier support. Relevant files are `benchmarks/n64/heldout_x5_v6/{x5v6_engram_real.h,x5v6_main.c,Makefile}`, `scripts/build_heldout_x5_v6.py` and `experiments/t64_quality/{test_heldout_x5_v6_engram_real.py,verify_heldout_x5_v6.py}`.

The Lead log's 15:5x entry records independently rerun 50 host tests, default-OFF text identity and ROWS12 build. Existing private manifest `working/heldout_x5_v6_rows12/rows12/g5l2/manifest.json` has ROM SHA256 `dc571417936b193911993debddf40f90e150c28e4b6dfdaddace4e853eacf1b5`, ROWS12 flag, 838,864 table sectors, start LBA 8192, last LBA 847055. Derived table+prefix occupancy is 433,692,672 B. This review inspected source/manifest/recorded test evidence; it did not rerun those tests.

Physical packed-row correctness/extraction timing, actual trained-table image/export provenance and real Engram plus MoE integration are distinct outstanding proofs. The builder currently rejects real Engram combined with MoE. Do not describe the dense extractor as unimplemented, rebuild it needlessly, or infer composed physical validation from its host build.

## Dense capacity estimate understates the same build's reported peak

Private root is `/Volumes/NVM/Tensor64-Private/working/`. Matched artifacts:

- `heldout_x5_v6_pifast/builds_fast_v3/g5l2/manifest.json`: ROM SHA256 `7bbe398a7add1fc35c4b02d46881226b5445a30b27447383d6d54a6b6b8c1b9e`, `rdram_estimated_bytes=7454880`.
- `heldout_x5_v6_pifast/captures/20261022T212932Z_fv3_r1/manifest.json`: same ROM digest and estimate.
- That capture's `strict.json`: `rdram_highwater_bytes=8126704` for all three cases, strict verification PASS.
- Public aggregate registry entry `pifast_v2` and its score note record the same high-water and timing validation.

Thus the estimate is 671,824 B below the reported peak for a matching ROM. The recorded peak is 529,224 B above strict, 230,524 B below stretch and 261,904 B below physical capacity (arithmetic). This does not establish a production layout or a general correction to other shapes.

The matched build is dense G5/R2/F1344, real Engram, ctx128, fast PI, text-pad8192, SD_BRAM=0, without ROWS12/overlap. The estimate uses asset/trace bytes and an aggregate runtime allowance; it is not an exact live-allocation ledger. The heap-derived high-water also includes reservations outside the allocator; it is not an independent stack-use measurement. Timing validity and capacity validity must remain separate.

Next proof: join the retained ELF/linker map, static data and allocator totals/used with concurrent ring, trace, framebuffer, logits, SDK/stack and workspace lifetimes. Avoid counting static sections twice. Retain a named unresolved residual; instrument a matching build only if existing evidence cannot close it. Validate another shape/flag set before generalizing. Do not refit frozen timing or add 671,824 B indiscriminately.

## Owner requirements and evidence rules retained

`docs/USER_REQUIREMENTS.md` October 12/13 overrides retain 256-token resident hot KV, persona=0 and a preference for preexisting admitted assistant examples. Current ctx128 is a runtime reference, not a replacement requirement. New teacher-generated dialogue remains a separately considered proposal. The 0.0079 NLL margin belongs to named pre-registered experiments, not all future comparisons. Current serialized SD-to-cart-SDRAM/libcart behavior is distinct from the separately measured SD-to-BRAM asynchronous path; neither supplies a combined real-MoE/fast-PI timing forecast.

The original model arms used pinned source `b086d5ec` and their own outputs; these canonical documentation corrections do not alter their frozen inputs. Follow-up addenda and original answers remain private under `working/training_panel/dispatch_v3/`.
