---
slice: OPR.99.0.2.1
candidate_sha: "26928242656e3767"
artifact_type: qa
verdict: PASS
money_evidence: T64MBOX1 v2 mailboxes valid; medians within 0.05 ticks of the
  photographed table; AUX acknowledged with guest active
evidences:
  - "1"
self_check: Read run.json, readback-table.csv and the staging hash myself;
  values match the runner's report
---

# Slice 01 proof 1: host-readable mailbox with magic, counter, checksum (PHYS diagnostic)

Author: t64-lead (not an independent review; t64-n64-runner produced the run). Candidate ROM sha256 26928242656e3767ad4690ca63275421a0f967962ea644bcb59a8e6f57cfb731 staged, byte-checked and held under the SC64 lock; one owner RESET at 19:35Z; the runner then read SRAM and cart SDRAM with the documented read-only downloads.

- Both 192-byte T64MBOX1 v2 mailboxes validate (version 2, sequence 2, no errors) and carry identical tables.
- Per tile body, medians M=1/2/4/8: 1157.58 / 1820.58 / 3146.64 / 5798.63 ticks, all equality flags true. The owner's photographed table: 1157.57 / 1820.57 / 3146.59 / 5798.64. Max median delta 0.05 ticks (0.07 including low and high).
- AUX ping and reboot were acknowledged (0xff000002) with the guest active. The guest-to-host USB completion marker is still absent: the USB debug path stays dead and is not needed.
- Label: PHYS diagnostic, not analyzer-grade; not a registered-prediction run, nothing scored.

Evidence: /Volumes/NVM/Tensor64-Private/working/physical-sc64/rsp-multipos-i4/sc64-fault-mailbox-screen-20261027T183212Z/timing-table-mailbox-20261027T190632Z-prep3/post-late-reset-capture-20261027T193800700501Z/ (readback-table.csv, run.json, SRAM and SDRAM dumps).
