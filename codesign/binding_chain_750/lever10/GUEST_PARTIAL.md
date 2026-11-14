# Offline guest probe: partial integration

## 2026-11-13 fresh build validation

Four bounded fresh builds completed successfully (600-second limit each): the
direct G3 builder, default-off wrapper, opt-in wrapper, and a second
default-off wrapper build at the direct builder's original output path. The
preserved command lines and full logs are in
`fresh-validation-20261113-175936/` beneath lever10; output directories are
`direct-archive`, `off`, `on`, and `direct`, respectively. Before the last
build, the first output was renamed from `direct` to `direct-archive` so the
same path could be reused without losing it. Inputs were the private
`working/b-vi34-sft-rom` export, architecture, extents and prompt, and the
Vault checkpoint named below; the builder verified its hash and export
structural/hash bindings. These bindings do not establish that the exporter
derived the weights from the checkpoint. The preserved commands use context
256, sustained physical-layout T75, text pad 4096 and MoE gap 4:1786048.

- The direct and same-path default-off wrapper ROMs compare byte-for-byte,
  as do their ELFs. Both ROMs are 66,715,648 bytes, SHA-256
  `84f38894930692c9ad067f592b5eee02e506720175d6accba2f0e5292d7580ec`;
  both ELFs hash to `29d2469168f33884cef8d39d023867503b251124f4b77c9f6b6800acb09a8d6e`.
- The separate-path off ROM hashes to
  `7a2894aa55071b42245a183cd95bffa48a9eeb42f49f0435a223bcf3768cd679`
  and differs from the direct ROM; the staged source trees compare equal,
  and embedded symbol data contains output-specific absolute source paths.
  The same-path comparison controls this path dependence.
- The opt-in ROM is 66,715,648 bytes, SHA-256
  `c1ce676263cbc0698a3ac335b40456fb02472b24af1ee11c5f16c50db6cb729e`;
  its ELF hashes to `261f97f2bdac8f7bb3350baeef80bd2ec4ff18e91c77cd03cbe2a80861815ea8`.
  The wrapper receipt records one staging operation, final source hashes and
  the actual suffixed build ID. The upstream manifest retains pre-staging
  hashes and the unsuffixed ID; use `on/lever10-build.json` for staged values.
  The builder completed its ROM post-processing, including the SRAM header
  patch. Its 6,820,256-byte RDRAM estimate is calculated upstream before
  probe staging and is not an opt-in runtime high-water measurement.
- The opt-in linked ELF reports text 290,744 B, data 53,564 B and BSS
  1,144,724 B; the RSP overlay reports text 1,080 B and data 3,104 B,
  within the separate 4,096-byte linked regions. These are link results,
  not dynamic fit or execution evidence. Five focused stage/wrapper tests
  passed. Compiler warnings are retained in the build logs.

No GPU, emulator, console, flash or service was accessed. Guest numerical
parity, cache coherence, queue/DMA behavior, dynamic RDRAM fit, physical
timings and the <=750 ms goal remain unverified; no hardware parity is claimed.

## 2026-11-13 continuation

`build_optin.py` delegates to the G3 builder and stages the probe only with
`--g3-l10-guest-shadow`, immediately before guest make. It requires a lever10
output root and sustained/physical-layout/T75 options; no hardware operation
is implied by that build option. The enabled ROM build ID gets a source-hash
suffix. The upstream manifest is calculated before staging and consequently
contains pre-staging source hashes and the unsuffixed ID; the wrapper's
`lever10-build.json` records the actual staged hashes and ID after a successful
build. The wrapper has unit coverage but has not completed a real builder run.

Three fresh pinned-input builds (direct, wrapper default-off, wrapper opt-in)
were stopped after blocking while reading the existing local
`/Volumes/Vault/Agentic/Tensor64/working/b-vi34-sft-rom/final-e1.pt` checkpoint;
the cause is unconfirmed. They produced no ROM, so default-off byte equivalence
and full fresh builder validation remain **NOT VERIFIED**. All three processes
were terminated. The source checkout and unrelated work remain untouched.

A separate fallback copied the preserved local lever9
`build-off-direct-archive/g5l2/source` and `build/obj/fsroot` into
`guest-archive-build-20261113/`, applied the stager, and invoked guest make
with the archived G3 physical-layout T75 geometry. The first attempt failed
because target `uint32_t` arguments did not match `%u` under `-Werror=format`;
`guest_probe.c` now casts the count fields and uses 64-bit DMA totals, and the
retry compiled and linked. Logs: `guest-archive-build-20261113/build.log` and
`build-retry.log`. This is an archived-source diagnostic, not a successful
fresh G3 builder run. The raw make ROM has **not** had the builder's telemetry
header patch or other post-build checks applied and must not be treated as a
capture-ready image.

- Diagnostic raw ROM: 66,715,648 B, SHA-256
  `b205f15d8b750831a8d4299495be5645e78ff98a7d1f0968a0f59e231bcd36a0`.
- ELF: SHA-256 `244451ca446c5f5f5cc51ffa11b7e610cf3d064b5035bb2cc5565629f449effe`;
  section totals text 321,484 B, data 22,784 B, BSS 1,144,724 B.
- RSP overlay ELF text 1,080 B and data 3,104 B; both fit their respective
  4,096-byte regions as linked, subject to runtime validation.
- `__bss_end` is 0x8016baf8 vs 0x8016a158 in the preserved off ELF, a
  6,560-byte linked static extent increase. The builds use different build
  IDs/source tags; this is a diagnostic comparison, not a controlled memory
  fit or a physical high-water. The four builder I-cache alias pairs pass;
  the static hotset audit also runs, and is not a performance measurement.
- Five stage/wrapper tests pass. The direct default-off ROM comparison,
  guest execution, actual queue/DMA/switch timings, numerical parity, dynamic
  RDRAM fit and <=750 ms physical goal remain unverified. No emulator, device,
  GPU, flash or server was used.

The following is the original prototype description, retained for context;
its statements about the wrapper and absence of a linked guest are superseded
by the continuation above.

## Original prototype record

This is a default-off staging prototype. It is **not yet wired into
`build_g3_stream_decoder_v1.py` or lever9's wrapper**; no new default-off or
opt-in ROM was built, and no guest was run. The existing <=750 ms target is
unverified. No physical measurements were made. The previous Ares RSP-only
results in RESULT.md are separate and do not validate this guest probe.

`stage_guest.py` applies a fail-closed transformation to an already fully
staged disposable G3 decoder directory beneath lever10. It adds the existing
integer overlay with a third, no-DMA command; registers the overlay after
`rspq_init`; and shadows 512-element `e2e_core.c` quantization sums. The CPU
sums remain authoritative and group mismatches are counted. No source outside
the staging tree is modified. This is instrumentation, not a performance
optimization: CPU sums are still calculated, and each shadow call drains the
RSP queue. The expert unpack command is linked but is not invoked.

Each call records VR4300 Count ticks around `rspq_write` plus `rspq_flush`,
and separately around `rspq_wait`. A same-overlay no-DMA command with the same
argument count follows each call, with separate submit/wait counters. It is a
fixed-order control: queue state, cache operations, scheduling and overlay
switching are not matched. Timings include software overhead and can overlap
RSP execution; they are not exclusive DMA or overlay-switch service times.
The reported 2 transfers and 1,056 payload bytes per call are **source-derived
counts**, not hardware counters; queue and overlay-loading transfers are not
included. Counters cover all matching calls from initialization, including
prefill, not isolated per-token or steady-state measurements. They are emitted
once after the sustained token loop. No explicit overlay-switch timing or
count is implemented.

Buffer path: CPU copies activations to an aligned 1,024-byte input, writes back
its cache, writeback-invalidates the aligned 32-byte output, submits the command,
waits for queue completion, invalidates output and compares eight sums. This
protocol is compiled only; no guest execution or physical coherence evidence
has verified it. The extra no-DMA overlay command changes the overlay image;
original Ares entrypoint/hash pins in RESULT.md do not apply to this image.

Validation performed on this checkout:

- `python3 -m unittest -v codesign.binding_chain_750.lever10.test_guest_stage`:
  3 passed, including staging on a preserved G3 source-layout reference,
  repeated-application rejection, output-path restriction, and symlink refusal.
  The report hook is placed before the unbraced token-report loop; no full
  guest compilation has yet validated the transformed main source.
- The N64 cross compiler compiled `guest_probe.c` to a MIPS object, and linked
  the staged `rsp_l10_guest.S` with libdragon `rsp.ld`. These checks do not
  link a guest ROM or prove integration correctness.
- No emulator was run: a full guest execution path with no GPU has not been
  established. No SC64, device, server, GPU, flash, production runtime or
  unrelated source was touched.

Remaining work: connect staging at the correct point in the G3 builder; build
and compare default-off A/A and opt-in ROMs with pinned inputs; prove image and
RDRAM fit; execute deterministic guest parity under an explicitly no-GPU
emulator path; measure overlay switches and characterize DMA with suitable
controls; integrate and test expert unpack if useful. Physical latency,
correctness and the <=750 ms goal require separately authorized physical
validation. No ABBA is recommended on this evidence.
