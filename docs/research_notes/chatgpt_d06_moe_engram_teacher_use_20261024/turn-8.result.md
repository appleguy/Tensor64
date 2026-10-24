# Turn 8: fail-closed checkpoint/build/compiled-ROM profile admission

**Review and correction:** Turn 7's ROWS12 effective-prime hash mismatch is correct; its 24 derived witnesses and ~99.95–99.97% *uniform-hash* row disagreement are analytic, not observed corpus behavior. However, `verify_heldout_x5_v6.py` **already supports manifest-specified rows, sectors and strides**; wholesale verifier refactoring is unnecessary. The missing high-risk check is **independent identity across three artifacts**: actual trained `EngramV2` tensor-header shapes/tokenizer, build/SD bank manifest, and the constants truly compiled into the ELF/ROM. A builder-supplied manifest alone cannot attest the compiled hash moduli, even if its Python oracle passes.

**Next valuable deliverables:**
- `turn-8.three_way_profile_handoff_draft.md`: full audit, an **additive** prime ROWS12 source-change map that preserves old physical fixtures/build IDs, explicit C/ELF-extracted profile requirements, trained checkpoint → INT4 bank contract, strict codec/scale/history checks and staged acceptance rules.
- `turn-8.three_way_admission_DRAFT.py`: 181-line standard-library metadata gate draft. AST parse **PASS**; **not executed**. Requires independent checkpoint, ROM/ELF and build receipts plus the 24 existing witnesses. Deliberately **rejects current legacy builds** lacking an ELF-derived profile and labels even a future success `METADATA_CONSISTENT_ONLY`, never a full C/ROM, checkpoint, quality or physical PASS.

**New exact capacity/accounting:** prime ROWS12 occupies **838,876 × 512 = 429,504,512 bytes**, LBA **8192–847067**. The eight last-table boundaries, **52 zero-filled unused row slots**, and **1,679,520 bytes total slack** were independently rederived. An additive prime ROM needs separate build flags/ID, manifest, host replay and output checksums; historical `--engram-rows12` must remain composite. `x5r_sanitize_scale` may rewrite even positive normal scales >=1, so a trained export must reject incompatible scales and require **zero runtime rewrites**.

**Still open:** an ELF-extractable compiled profile, an independently inspected actual CDB3 checkpoint header, checkpoint-bound trained-SOL11 row/K/V export, compiled C parity, Q16 tokenizer/sentinel/external history, exported BPB and physical timing. The current Q16 dense CE head screen is independent and should not be blocked. No repository files edited or committed; no tests beyond draft syntax parsing, no checkpoint/GPU/teacher/console work.

STATUS: CONTINUE
