# RDRAM matched row-pair probe

**Evidence label: HOST-BUILD.** This directory defines one ROM with a matched load/store loop, six pair geometries, per-repetition randomized ordering, paired cached-null controls, and a final Count-versus-VI calibration record. No console capture exists here. Do not use this probe to change RDRAM or PI timing.

## Host workflow

```sh
python3 -m unittest -v test_verify_capture.py
make N64_INST=/Users/tech/.local/share/n64-toolchain \
  BUILD_DIR=/Volumes/NVM/Tensor64-Private/working/rdram_rowpair_probe/build_v1 \
  T64_ROWPAIR_BUILD_ID=<committed-source-id>
python3 write_build_receipt.py --rom t64_rdram_rowpair_probe.z64 \
  --case-list /Volumes/NVM/Tensor64-Private/working/rdram_rowpair_probe/build_v1/case_list.json \
  --build-id <committed-source-id> \
  --build-dir /Volumes/NVM/Tensor64-Private/working/rdram_rowpair_probe/build_v1 \
  --output /Volumes/NVM/Tensor64-Private/working/rdram_rowpair_probe/build_v1/build_receipt.json
```

The private build directory keeps ELF, generated case list, logs, and receipt out of Git. The ROM in this directory is ignored by Git. The build receipt binds the committed source identity, ROM SHA-256, and canonical case-list hash. `write_build_receipt.py` is host-only and does not contact SC64.

## Measurement contract

- Timed target addresses use the uncached KSEG1 alias; one 32-bit load or store alternates between pair address A and B on every loop iteration.
- Every target row is paired with a cached KSEG0 hot pair using the same `pair_kernel` and 2,048 operations. The null and target rows run adjacently in randomized order; the verifier reports each target-minus-null Count delta.
- The twelve target rows cover six explicit address pairs, each for load and store. Case order is independently shuffled for each of seven repetitions.
- The VI is off for row-pair windows. Only Count start, Count end, raw Count delta, mode, addresses, and integrity digest are reported for each sample. The probe emits no bandwidth or elapsed-time claim from those windows.
- A final standalone calibration configures a standard libdragon 320x240, 16-bit VI mode, counts 120 `VI_V_CURRENT` rollovers, and records raw Count ticks. The verifier may estimate Count Hz using the nominal region field rate, but labels it as a cross-counter estimate rather than an SI-traceable calibration.
- Boot/end PI DOM1 and readable static RI timing readbacks must match. RI and PI timing fields are read only. Dynamic RI current-load and write-only RI WERROR values are diagnostic, not equality gates.

See `docs/research_notes/2026-10-29_rdram_rowpair_design_v1.md` for source comparison, `docs/research_notes/2026-10-29_rdram_rowpair_preregistration_v1.md` for fixed predictions, and `docs/research_notes/2026-10-29_rdram_rowpair_dry_run_recipe_v1.md` for the Lead-only dry run. The verifier labels accepted offline captures `UNBOUND`; this host build alone is not `MEASURED-PHYS`. No independent review has been requested or performed.
