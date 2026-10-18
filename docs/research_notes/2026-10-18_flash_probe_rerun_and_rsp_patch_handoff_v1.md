# Handoff: Flash - rerun SD/streaming probes on a powered console, add deployed-pipeline gates, then RSP audit patches (2026-10-18)

Owner-approved console use. Follow `docs/infra/SC64_DEVICE_SHARING_PROTOCOL.md` exactly (`scripts/sc64_lock.py` session,
`t64_crash_recovery_install()` first line, `scripts/sc64_console_reset.py` to recover). Canonical checkout on main; guard
script per unit; stage only your files; trailer `Co-Authored-By: Gemini Flash (agy) <noreply@google.com>`.

Context: `2026-10-17_sd_streaming_probes_v1.md` (Luna D, d6a0f82) - all three probe ROMs (P-A/P-B/P-C) uploaded but the
uploader logged "no response for [Halt]/[Reboot] AUX message" and the guest printed nothing. Most likely the console was
powered off or hung; the owner is powering it on. Your own earlier physical results: `2026-10-17_sd_measured_v1.md` v1.1
(6ab8e71: SD 793 us p50; SD issued during PI DMA serializes, ~5.29 ms stall) and RSP audit v1.1 (2a94604).

## Step 0 - console sanity (stop if it fails)
Inside a lock session, run a known-good ROM you used on 10-16 and confirm guest USB output and AUX ping/halt responses.
If AUX still does not answer, stop and report exactly what you saw; do not retry in a loop.

## Step 1 - rerun Luna D's three ROMs unchanged
`scripts/run_sd_streaming_probe_physical.py` with the saved ROMs (SHA-pinned in the report). Record receipts next to the
existing ones. If they still produce no guest output while your known-good ROM works, debug the probe ROM startup
(crash-recovery output, DFS mount, heap) with minimal changes and report the cause.

## Step 2 - deployed-pipeline gates (GLM Full r1 triage; probes handoff addendum)
Build on the deployed bit-exact e2e decoder ROM (433 ms/token, `2026-10-16_engram_parity_root_cause_v1.md`):
- **P-A gate:** issue one 4 KiB SD read (read-only, random LBA in a pre-agreed region) mid-token for 1,000 tokens;
  pass if added time < 20 ms/token and 0 FPGA errors. Report Δms/token p50/p99.
- **P-C gate:** a dummy continuous 1 MB/token PI DMA into a scratch buffer during the token loop; report Δms/token.
  Δ <= 20 ms/MB keeps streamed experts alive; Δ >= 56 ms kills them.
Outputs must still be bit-exact vs the simulator for the decoded tokens (the probes must not perturb compute).

## Step 3 - RSP audit v1.1 patches (only after Steps 1-2)
Implement the surviving low-risk opportunities from v1.1 (~2.68 ms/token total) one at a time behind a build flag; each
must stay bit-exact on the 5-prompt e2e check and show its ms/token on hardware. Commit each separately.

Write `docs/research_notes/2026-10-18_flash_probe_rerun_v1.md` (Step 0-2 results, MEASURED-PHYS labels) and append the
Step 3 results; add cursor markers `FLASH_PROBE_RERUN_DONE` / `FLASH_RSP_PATCH_DONE`. Push and stop after each step's commit.
