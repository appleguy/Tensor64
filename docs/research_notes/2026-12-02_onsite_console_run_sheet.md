# On-site console run sheet — night of 2026-12-02 (t64-lead)

Purpose: one visit turns the console back on and produces, in order, every physical number the
programme is waiting for. Written 2026-12-01 before the visit. The fault is in
`2026-12-01_console_boot_diagnosis.md`.

**Who does what**
- On site (owner or helper): steps 1–2 only (hands on the hardware). Everything after needs only
  power cycles, which the owner can also do remotely.
- Remote (t64-lead from the Studio, via `ssh mac.local`): staging, listening, logging. Every console
  step runs under `sc64_session` (shared flock + fleet lease). One ROM at a time.
- Each new ROM needs **one power cycle**. An upload only stages the ROM, and these ROMs do not
  accept an AUX reboot (`T64_SC64_DEV_RELAUNCH=0`). The SC64 keeps the staged ROM and boot mode
  through a power cycle (verified 2026-12-01).
- Every run is recorded with ROM SHA-256, UTC start/end and raw log path. Failures stay on record,
  separate from passes.

## Staged artifacts (all on mac.local)

| id | ROM | SHA-256 | what it answers |
|---|---|---|---|
| H2 | `/tmp/t64hello/hello.z64` (liveness, prints forever) | `d3b5635439da67d2aca387a6190d888080e7167a310e5d703342e9bcddfe74b9` | does any ROM reach `main()` |
| PW6 | `/tmp/pebble-run/benchmarks/n64/pebble25_demo/pebble25_demo.z64` (W6 pack, greedy; the frozen "mode C" ROM) | `dafbd45f321c276a30eeff47a52b0b9a24a43954ceab3ec63cdb0cbdae656258` | first physical Pebble tokens; frozen prediction **0.969924 s/token** (PI-wall ledger) |
| PR1 | `~/T64-build/pebble-rom-20261201/benchmarks/n64/pebble25_demo/pebble25_demo.z64` (λ=0.01 **GPTQ** pack `9589ebb2…`, sampling on) | `0d425a7e998b5d5f6d6290b101bfdca7c44b51d44b6e673602c6d15c274f694e` | adopted pack on hardware; ledger **0.761267 s/token** |
| PC1 | mac.local `~/T64-build/pebble-rom-chat-20261201/benchmarks/n64/pebble25_demo/pebble25_demo.z64` (**repaired Pebble-25M-Chat**, GPTQ λ=0.01 pack `b78a4396…`, 8 chat prompts `User: …\nAssistant: `, sampling on, 48 tokens; owner pick 2026-12-01: base + chat) | `a3e83b914e024cc44e04c4ae1c14bf341028aeb3ac032005980102a5fe890445` | first chat-tuned Pebble on hardware; same bytes as PR1, so ledger **0.761267 s/token** |
| Q6-C | mac.local `~/T64-build/20261201/benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6_candidate.z64` (rebuilt 2026-12-01; **not** the old anchor `c842454f…`, re-pin for P1) | `94cf9cc38164b7aae30eea14bc1d2fe2aec1ac43ae6cd26356f9d0677292232a` | Q6 P1 |
| Q6-P | same dir, `rsp_multipos_q6_probe.z64` (T7 all-8 + T8 sums-zero fixtures; EXPECT hashes in `team/q6/q6-build-gate-20261201.md`) | `9fdb3842ce942463f8482f9515eb646a9a84630b9cd20a7adf129739216b1061` | Q6 P3 |

**Caveat for PW6/PR1.** The demo decodes on the VR4300 CPU loop, not the RSP tile kernel. The ledger
seconds are PI-wall prices that assume the RSP path. A measured number far above 0.97/0.76 s means
CPU-bound decode, not a falsified PI ledger. Report both the per-token `ms` and `pi_ms` columns the
ROM prints.

## Steps

**0. Before the visit (remote).** Stage H2 in direct mode and start the listener:
`ssh mac.local 'cd /tmp/pebble-run && UPLOAD_ARGS=--direct nohup python3 arm-and-listen.py /tmp/t64hello/hello.z64 1800 T64HELLO,tick=5 > arm-hello-visit.log 2>&1 &'`

**0b. Re-arm from the consolidated console-kit (remote; preferred after 2026-12-01).**
The arm/listen tooling now also lives on the shared volume — copied 2026-12-01 into
`/Volumes/NVM/Tensor64/work/console-kit/` (pebble-run without `.git`, plus t64hello; the copy's
`arm-and-listen.py` `sys.path` is location-independent; `/tmp/pebble-run/.git` retired as
`.git.retired-20261201`; `/tmp/t64hello/hello.z64` stays in place, SHA-256 `d3b56354…`).
Use this to arm or re-arm H2 (e.g. after a power cycle or an expired listen window):
`ssh mac.local 'cd /Volumes/NVM/Tensor64/work/console-kit/pebble-run && UPLOAD_ARGS=--direct nohup python3 arm-and-listen.py /tmp/t64hello/hello.z64 1800 T64HELLO,tick=5 > arm-hello-visit.log 2>&1 &'`

**1. Reseat (on site, console OFF).** Remove and firmly reseat the Expansion Pak, then the SC64
cart. Check both edge connectors for debris. Power ON.
- Pass: `T64HELLO,tick=` lines in `arm-hello-visit.log` within 10 s. → go to 3.
- Fail: the last PI I/O is still `0x10001140` → step 2.

**2. Isolate the Expansion Pak (on site, console OFF).** Swap the Expansion Pak for the Jumper Pak.
Power ON (H2 is still staged).
- H2 passes → the Expansion Pak (or its slot) is the fault. Pebble needs 8 MiB, so stop here and
  record it. A replacement Pak is the owner's call.
- H2 still fails → cart/console fault. Run `sc64deployer test` (cart SDRAM self-test; overwrites the
  staged ROM). Record it and stop.

**3. Pebble mode C, W6 (PW6).** Remote:
`python3 scripts/run_pebble_demo_physical.py --build <dir of PW6> --output <create-only evidence dir> --expected-sha dafbd45f…`.
Then one power cycle. Record `PEBBLE_START`, every `PEBBLE_TOKEN` (ms, pi_ms, pi_bytes) and
`PEBBLE_DONE`. **This is the programme's first physical Pebble token rate.**

**4. Pebble, real λ=0.01 pack + sampling (PR1).** Same runner with `--expected-sha 0d425a7e…`,
then one power cycle. Same columns. Also check that `PEBBLE_DECODE,sampling=1,...` is printed.

**4b. Repaired chat (PC1).** Same runner with `--expected-sha a3e83b91…`, then one power cycle. Same
columns. Record the answers verbatim for the owner (`2026-12-01_pebble25_chat_checkpoint_eval.md`).

**5. Step 9: PI rate at pack scale** (`b-lorme`, `archive/paperclip-workspace/lead/pebble25-opt/STEP9_RUN_SHEET.md`).
Prediction fixed beforehand: 0.9432 s for 18,361,720 B at 19.468 MB/s. Decision rule: < 18.4 MB/s
restates every π-based s/token figure; ≥ 18.4 retires step 9 with no number changing.

**6. Q6 P1, then P3** (`docs/research_notes/team/q6/q6-test-plan.md`). P1: `f901620c`, expect
128/128 twice and `DONE ok=1`. P3: T7 all-8 fixture gives all-zero rows; T8 sums-zero fixture gives
output equal to the raw dot.

**7. Park.** `python3 scripts/sc64_console_reset.py` (park ROM). Release the lease. Results go in
the private store; summaries and hashes go in `docs/research_notes/`.

## Time budget
Steps 1–2 take ~10 min on site. Steps 3–6 take ~45 min each at most (runner session limit 1,200 s
plus upload). Total ≤ 3 h, with remote power cycles between steps.
