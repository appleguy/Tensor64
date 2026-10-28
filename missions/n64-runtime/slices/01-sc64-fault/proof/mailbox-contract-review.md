---
slice: OPR.99.0.2.1
candidate_sha: 26928242656e3767ad4690ca63275421a0f967962ea644bcb59a8e6f57cfb731
artifact_type: qa
verdict: PASS
money_evidence: T64MBOX1 v2 records validate in SRAM and cart SDRAM;
  screen-table values agree within 0.07 ticks.
evidences:
  - "1"
  - "2"
self_check: Verified run.json, raw mailbox fields and FNV-1a checksums, readback
  table, candidate ROM hash, owner photo hash/visible table, and related queue
  transitions.
---

## Independent review of slice 01 proof items

Verdict: PASS for proof-contract items 1 and 2 on the supplied physical diagnostic evidence. This is a contract-evidence review, not analyzer-grade timing and not a registered-prediction result.

### Item 1 — host-readable mailbox

Run evidence: `/Volumes/NVM/Tensor64-Private/working/physical-sc64/rsp-multipos-i4/sc64-fault-mailbox-screen-20261027T183212Z/timing-table-mailbox-20261027T190632Z-prep3/post-late-reset-capture-20261027T193800700501Z/run.json` (SHA-256 `1b6381890c8df34a2e39762d1fa550bb10e30edfd84c9acf5b8a740539348bf7`). It records ROM SHA-256 `26928242656e3767ad4690ca63275421a0f967962ea644bcb59a8e6f57cfb731`, `sc64_session` held during the run, and read-only SRAM/cart-SDRAM reads. The run is labeled PHYS diagnostic, no prediction; the passive USB completion marker was absent and readback followed the bounded diagnostic timeout.

I decoded the first 192 bytes of both retained dumps and independently recomputed the source-defined FNV-1a checksum over bytes 0–187. SRAM SHA-256 `f725d1ac7e7d6cc88b9b18219df5af6437338597ada1095b71b0871dda0be6dc`: T64MBOX1 v2, sequence 2, target `0x08000000`, stored/computed FNV-1a `494ae3fc`. Cart-SDRAM SHA-256 `a5adcccef4f0e20735951c890ea8ad889f550b696cf8d9696b8f0d66129b999b`: T64MBOX1 v2, sequence 2, target `0x13f00000`, stored/computed FNV-1a `983ceaa7`. Both records contain identical four-row tables and all `eq` flags are true; the CSV is SHA-256 `d797532bb0778b3d783cd2e5231957169b8e64857472a382ea5cb4bc69e4c667`.

### Item 2 — owner screen read

The closed owner-screen row `qitem-20261027135044-5d803766153ea184` records the lead's report that the owner read the staged table and identifies photo SHA-256 `d76347317c157c20ed35eaaee00c9418488f488ad95d7f028eae820f7f1487fd`. That hash matches the retained private photo, which visibly shows M=1/2/4/8 values and says “PHYS screen readout; not analyzer-grade.” The readout note `docs/research_notes/2026-10-27_rsp_multipos_i4_screen_readout_v1.md` carries the same classification and no-raw-samples limit. Its screen ROM hash is `0e7cae96bc1c4c0dc325c9ace02c4ac857f4cfe8fce50eac3ee919b9bf63ea3a`; the mailbox ROM source diff adds table serialization/mailbox writes without changing the probe timing loop.

The mailbox table's medians differ from the screen by at most 0.05 ticks and its low/high values by at most 0.07 ticks; equality flags agree. Values are close, not byte-identical. The owner attribution comes from the lead's queue transition; this review verified the linked photo bytes and visible table, not who operated the camera.

### Hardware-loop opening

Both slice 01 evidence items are covered, so slice 02 can open for planning and prediction registration. A separate PHYS diagnostic row, `qitem-20261027194042-0985b83cb8d9bfa4`, records AUX restarting the active sequence-2 guest and booting a different sequence-3 ROM after upload, with zero owner RESET presses. It is not a registered prediction.

Before the first slice 02 console run, commit its Tick prediction, then dispatch the run to `t64-n64-runner` under the SC64 session lock. Attach one run.json, strict-verifier output, and post-run score; preserve raw artifacts privately. The guest USB completion marker remains absent, but the slice 01 contract is met by the host-readable mailbox path. No console access or raw-capture changes were made in this review.

## Media

![mailbox-timing-table-phys-20261027.md](mailbox-timing-table-phys-20261027.md)
