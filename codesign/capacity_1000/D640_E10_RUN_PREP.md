# D640 E10 footprint and retained console runs (b-a7fo)

## Host audit of retained exact-link evidence (2026-11-18)

Read-only verification of archived ROMs and linked ELFs against the physical
runner inputs, ELF BSS against link maps, SD extent and SHA against the
in-session bank check, and all 128 indexed input/output IDs and logits CRCs
against each ROM's own SHA-pinned host oracle. SRAM final/guard data and USB
stack paint came from the same respective run directories. This was not a
new console run.

| D640 E10, ctx256, split expert ring | RDRAM high-water | Strict margin | Stack paint | Mean decode ms/token |
|---|---:|---:|---:|---:|
| 8K random-init, `699acd5e` | 6,939,952 B | 657,528 B | 17,232 B | 1,152.542 |
| 16K random-init, `abdbca11` | 7,533,936 B | 63,544 B | 17,280 B | 1,160.050 |
| 8K trained step 17,172, `14e12b4a` | 6,939,952 B | 657,528 B | 17,232 B | 1,154.328 |

All three report 255 successful runtime guard checks. For each, the sampled
peak reconciles as `8 MiB - heap arena + peak used`; stack reservation is
already charged outside the arena. Paint measures post-start writes, not a
proof of worst-case stack. The 8K-vs-16K random-init footprint difference
(593,984 B) splits into 528,384 B lower heap peak, numerically equal to the
head size difference, and 65,600 B less outside the arena, matching the
linked BSS-end difference. This comparison is **not** a controlled A/B
attributing every byte or the 0.65% timing difference to vocabulary alone.
Timing here sums the individual decode token intervals at 46.875 MHz and
excludes prefill; ignore the wrapped, core-clock estimates in the original
run notes below.

The historical 8K trained link is the admission reference. The 16K random
link establishes fallback-geometry capacity only: it is not a drop-in
trained fallback or tokenizer-compatible peer. Do not spend the old
657,528 B margin as a current-link budget. A nominated trained
primary/fallback with a changed tokenizer/controller/quantization needs its
own exact-link ledger; runtime guard + stack remeasurement only under
separate admission.

Reproduce from the repo root (reads archives, no runner or target access):

```sh
python3 benchmarks/n64/g3_champ16k_runtime_v1/audit_d640_footprint_pair.py \
  /Volumes/NVM/Tensor64-Private/working \
  --nm "$HOME/.local/share/n64-toolchain/bin/mips64-elf-nm" \
  | diff -u codesign/capacity_1000/d640_retained_footprint_receipt.json -
```

## Historical run prep (original scope: b-a7fo.1)

Build: /Volumes/NVM/Tensor64-Private/working/d640-synth/build_e10_run2/g5l2 (HEAD dac9c33e + host_engram_replay D640 fix), ROM 66,813,952 B = 0x3FB8000 <= 0x3FE0000, sha256 431a5d1c4bf42c6a..., --moe-gap 4:5236544 confirmed (cart_windows check pass, read ranges end 17,104,640 in core4; no extent over 0x3800000).
Flags: --g3-sustained --g3-physical --g3-t75 --g3-ring-regions --g3-stack-paint --g3-rows-on-sd --g3-sd-extents bank_extents.json ([[8192,838876]]) --moe-gap 4:5236544.
Expected (host oracle, 128 lines idx/in/out + 5 crc): /Volumes/NVM/Tensor64-Private/working/d640-synth/e10_expected-t75.txt; run with T64_G3_ASSETS=/Volumes/NVM/Tensor64-Private/working/d640-synth/build_e10_run2/host_assets_root/fsroot (needs g3_rows.bin and ../z3_head_host.bin; rows-on-SD moves rows out of fsroot).
Bank: /Volumes/NVM/Tensor64-Private/working/d640-synth/e10/sol11_bank.bin 429,504,512 B sha256 f8746c4ab531fec074fcdea65078a26e4f53e4be3b20a5db37c1a9f651e388dc.
Verify ROM: /Volumes/NVM/Tensor64-Private/working/d640-synth/verify_e10/sd_file_verify.z64, BANK_PATH /tensor64/d640-e10-synth.bin (the bank must be on the card under this FAT name at LBA 8192), BANK_BYTES 429504512.
Fixed: host_engram_replay.c used X5E_VEC (512) for D-sized norms/k/v/crc (oracle exit 3 at D640); guest G3_DIAG crc in stage_sustained_guest.py likewise.
Run: python3 benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py --build /Volumes/NVM/Tensor64-Private/working/d640-synth/build_e10_run2/g5l2 --verify-rom /Volumes/NVM/Tensor64-Private/working/d640-synth/verify_e10/sd_file_verify.z64 --bank /Volumes/NVM/Tensor64-Private/working/d640-synth/e10/sol11_bank.bin --bank-sha256 f8746c4ab531fec074fcdea65078a26e4f53e4be3b20a5db37c1a9f651e388dc --expected /Volumes/NVM/Tensor64-Private/working/d640-synth/e10_expected-t75.txt --output <dir>/raw-1 --verify-timeout 1200 --wait-timeout 3600 --hold-timeout 3600
Console numbers (peak stack, RDRAM high-water, headroom, exact, ms/token): not measured; t64-sd-usb has not written rows (SD init Locked twice).

## Pass 6 (exFAT card, rows LBA 8388608)
Card exFAT part@2048 spc=256, 250,347,520 sectors (119.38 GiB). Old bank /g3-sol11-trainedgeom-synthetic* at LBA 414208..1253119 (untouched). D640 bank /tensor64/d640-e10-synth.bin extent [[3771392,838876]] (FAT cluster span 838912), sha f8746c4a verified in-run twice.
Rows: LBA 8388608..8399487 (10,880 sectors), unallocated (exFAT bitmap clear, no file/dir overlap, max allocated sector 4,610,303); old content sha 5fe6b3a8 (stale), written + read back byte-exact (sha da9abb04), guards 8192/847067/3771392/4610267/414208/1253119 identical before/after. Rows persist; no rewrite needed for later runs.
Build: build_e10_run4/g5l2 (commit 69359674), ROM 66,813,952 B = 0x3FB8000, flags + `--g3-sd-rows-lba 8388608 --g3-sd-extents bank_extents_exfat.json` ([[3771392,838876]]), --moe-gap 4:5236544. Expected output unchanged (rows bytes identical; e10_expected-t75.txt). Host card-image verify at the new LBA: 0 mismatches.
Runs (run_sustained_physical, run3_out/): #1 map_layer_size record_end=786304 vs 980416: x5v6_main.c MAT_ROWS/COLS were D512 literals; fixed to E_QD/E_D (69359674). #2 (run4 ROM) bank verify OK, guest fails ERROR X5_STEP step=tile_wait_timeout rows=512 tile=0 at pos 0 (first RSP tile at D640 never completes on hardware). Stopped after two failures.
Numbers: peak stack, RDRAM high-water, headroom, exact, ms/token: not measured (no token completed).
Next: debug the D640 first RSP tile on hardware (kernel c1f4fd8d passes host oracle; suspect guest-side D512 literals in the RSP dispatch/DMEM layout for 640-wide qx/attention, e.g. x5v6_main.c ENGRAM_PROJ / rows=512 tile path); sd_release not needed again unless rows rewritten.

## Pass 7: PASS on console (build_e10_run5, d78267f9)
Cause of pass-6 tile_wait_timeout: guest polled DMEM 0xA4000F24 (D512 GV_PARAM+36); D640 GV_STATE=0x220, GV_PARAM=+0xA00 so the counter is at 0xC44. tile_epilogue.h/ffn_overlap.h now derive it from E_D_CFG. ROM unchanged size 0x3FB8000, sha 0ebf4a74.
Run (run5_out/raw-1): PASS, 128 token IDs + logit CRCs exact vs host oracle; bank re-verified in-session.
Peak stack 17,240 B (paint 62,848 B, hit=1). RDRAM high-water 8,033,392 B: over strict 7,597,480 by 435,912 B; under stretch 8,357,228 with 323,836 B headroom. heap peak 6,451,224 B.
Time: phase start->end 3,418,851,127 ticks = 36.47 s for 128 prompt + 128 generated positions = ~142 ms/position, ~285 ms per generated token (ticks counter assumed 93.75 MHz).

## Pass 8: split ring (--g3-expert-slots 2) PASS on console (build_e10_runJ, 1c73b893)
Run (run6_out/raw-2): PASS, 128 token IDs + logit CRCs exact; peak stack 17,280 B (paint hit=1).
RDRAM high-water 7,533,936 B: under strict 7,597,480 by 63,544 B (-499,456 B vs pass 7). heap peak 5,955,864 B (-495,360 B), heap total 6,810,536 B.
Time: phase start->end 2,819,887,519 ticks (pass 7: 3,418,851,127; same 93.75 MHz assumption: 30.08 s, ~235 ms/generated token vs ~285 baseline, -17.5%). No prefetch-overlap regression measured.
Tests: test_x5v6_sched and test_ring_regions pass with X5V6_EXPERT_SLOTS=3 (old timing asserts kept) and =2 (split-ring fence asserts).

## Pass 9: E_VOCAB 8192 PASS on console (b-a7fo.3, ROM 699acd5e, v8k/build2/g5l2)
Rows (8192 x 340 B, 5440 sectors) at LBA 8400000 over SC64 USB after sd_release (sd_rows_card.py usb needs the N64 SD lock released first: upload sd_release ROM, debug until G3_SD_RELEASE, then usb_rows in the same session); readback 0 mismatches, guards 8192/847067/3771392/4610267 identical. Bank unchanged (f8746c4a, same extent).
Run (v8k/run1_out/raw-1): PASS, 128 token IDs + logit CRCs exact vs v8k/expected-t75.txt. Peak stack 17,232 B (paint hit=1).
RDRAM high-water 6,939,952 B: under strict 7,597,480 by 657,528 B (16K split ring 7,533,936: -593,984). heap peak 5,427,480; heap total 6,876,136. Head 569,664 B (16K 1,098,048).
Time: 2,286,647,768 ticks = 24.39 s (93.75 MHz) = ~190.6 ms/generated token vs 16K split ring 2,819,887,519 ticks (pass 8, ~235 ms): -18.9%. No same-session ABBA run.

## b-ecz.4: REAL-weights D640 8K ROM on console PASS (t64-hw-sonnet, 2026-11-16)
Weights: ckpt_step_17172 (EngramV2, 805.3M table params), 8K tokenizer 27ac228a; export commit 13c34a11 (export_g3_checkpoint.py D640/8K); bank sol11_bank.bin sha 9fd20bfd6c25b72a52808468dc448946ffd05ac2726c4afc0a5ed847b35c8bdf written in place at card extent [[3771392,838876]] (card MATCH after USB write), rows at LBA 8400000. ROM build_card/g5l2 sha 14e12b4a (extent differs from the exporter's [[8192,..]], which overlaps live exFAT data). Files: Tensor64-Private/working/b-ecz4 (run1_out/raw-1, RUN.md).
Run: PASS, 128 physical autoregressive token IDs and logit CRCs exact vs host C sampler (expected-t75.txt sha 9b68cddd; torch also agrees 128/128). Bank extent + SHA reverified on console.
Peak stack 17,232 B (paint hit=1). RDRAM high-water 6,939,952 B (657,528 B under strict 7,597,480); heap peak 5,427,480; heap total 6,876,136.
Time: phase start->end 2,638,846,460 ticks = 28.15 s (same 93.75 MHz assumption as pass 9) = ~219.9 ms/generated token, +15.4% vs synthetic bank pass 9 (190.6). PI wait ~45% of the run; real data/bank is slower than synthetic; attribution toward 750 is b-ecz.3. Single run, no ABBA. Note result.json reports ticks_per_second 46,875,000 (would double all ms figures); unit not reconciled yet.

CORRECTION 2 (supersedes the ms/token figures above, including the first correction): the console tick is CP0 Count at 46,875,000 Hz, and the 32-bit phase counter wraps during the run (X5P pass-64 ticks restart at 70M), so phase end minus start is invalid. The authoritative figure is the 128 per-token receipts (T64BENCH,G3_SUSTAINED_TOKEN in run1_out/raw-1/telemetry.txt):
Real-weights D640 8K: **1154.3 ms/generated token** (mean of 128): model stages 148.6, Engram 7.8, SD job 7.3, SD PI wait 0, other (chain PI waits, uninstrumented) 990.6.
Pass 9 synthetic bank (same receipts method): 1152.5 ms/token (other 989.5), so real vs synthetic is +0.15%, i.e. weights do not change speed. The earlier 190.6 / 235 / 285 ms/token for passes 7-9 came from the wrapped phase delta at 93.75 MHz and are wrong; the 16K D512 trained ROM was 928.6 (TRAINED_ROM_GAP.md), so D640 E10 8K split ring is ~+226 ms/token slower than that ROM, not faster. Target 750 ms needs about -404 ms/token, nearly all in the ~990 ms chain/PI "other" bucket (PI bytes ~14.8 MB/token, ~43% PI wait per X5P). b-ecz.3 attributes that bucket.

## Frozen trained 8K tokenizer: host cart parity (2026-11-18)

The tokenizer named in b-ecz.4 is ByteLevel BPE with regex splitting, not the
teacher-matched LFM3 8K tokenizer. Its exact tokenizer SHA-256 is
`27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611`.
Two deterministic `T64TOKC1` builds yielded 374,824 bytes, SHA-256
`3e8cefea2dfbf065663c07751f72571a600b419153be2947b078bcf95e20b635`.

- The unmodified C cart reader checked all 8,192 piece byte strings, 256
  byte-to-ID mappings, nine control IDs, and 7,927 merge result IDs and ranks.
- The existing ByteLevel C encoder matched Hugging Face `tokenizers` 0.23.3
  exactly for 2,407 accepted controller-ASCII samples, including every ordered
  pair of control strings. All accepted samples decoded back to identical bytes.
  129 out-of-domain samples were skipped; this does **not** establish Unicode
  encoder parity. The incumbent 16K regression fixture passed separately.
- The asset fits the inherited 756,776-byte visitor fixture cart slot with
  381,952 bytes to spare (`PASS_LEDGER_V2_LIMITED`). This is cart space, not
  measured RDRAM savings. It is not a trained ROM link or certification.

Reproduce from the repository root with the frozen tokenizer and the sealed
controller panel mounted. Point `T64_TEST_TOKENIZER` at the frozen JSON and
`T64_TEST_TOKENIZER_SHA256` at the hash above, then run
`python -m benchmarks.n64.g3_champ16k_runtime_v1.test_visitor_cart_encode`.
The hash guard rejects a mismatched tokenizer before building. Next: bind the
exact asset and control map into a trained D640 host-only link, and recheck its
map and guard/stack accounting before taking any physical measurement. The
trained 16K fallback remains unqualified.

### Exact trained 8K visitor candidate: linked, not booted

Opt-in `build_visitor_demo.py --trained-export-manifest ... --stack-paint`
binds the trained step-17,172 base ROM and ELF, export manifest, tokenizer and
control-map hashes. It retains the trained SD embedding rows and validated MoE
gap; it does not copy the external rows into cart. The visitor sampler and model
assert equal 8,192 ID capacity at compile time. The existing physical visitor
runner rejects this host-only artifact before requesting device access.

ROM `363056d20db4a56c161436a5efaf5e9726dbd0be9fbff90d9e68723f7434254c`
(66,682,880 bytes) and ELF `73b613c7f218c26ca6c14402dd52ac5f1c8bb720960d5f53bc09de9ad4f18cf5`
are retained with their map, source-tree digest, control map, and link logs in
`Tensor64-Private/working/d640-visitor-host-link-20261118`.
The seven link-time I-cache alias checks and relocated cart read-window checks
passed. The actual ROM slice at offset 1,084,560 hashes to the exact 374,824-byte
frozen tokenizer asset above.

The link map and ELF agree on BSS end `0x8015d128`. Link prefix is 1,429,800 B,
with a 65,536 B stack reserve and a 64 B heap guard. This leaves a calculated
6,893,208 B heap arena. The compiled strict limit of 7,597,480 B allows at most
6,102,080 B of observed heap use, **not** a measurement of what the interactive
visitor uses. Compared with the retained benchmark link, the static prefix is
17,072 B smaller; this does not imply the same difference in live high-water.
Stack paint is compiled in but neither the live watermark nor the guarded peak
has been measured. The trained 16K fallback is still unqualified.

Host regression: sampler/backend tests passed under ASan/UBSan at 8K and 16K.
Bootstrap, control-map, cart-gap and trained-binding checks passed; the last
rejects an alternate same-size tokenizer, a missing runtime guard and a modified
export manifest. The next qualification is an exact trained interactive
prompt/ID/logit oracle and a fresh measured memory/stack capture on a separately
admitted path. Nothing here changes Falcon W8 lane 957.

### Trained interactive C oracle (host only)

The retained CPU replay reproduced its earlier 128-output benchmark receipt
byte-for-byte before changing the input sequence. The interactive host adapter
then used the tokenizer bytes sliced from ROM `363056d2` and the production C
visitor template/backend/sampler. It used the trained weights and logical Engram
SD bank through CPU reads, not N64 code or PI transactions. Frozen HF tokenizer
plus independent template assembly matched the 10-, 11-, and 15-ID prompts.
An independent integer repetition-penalty argmax matched all **192/192** C
selections on their actual Q6 vectors. All three prompts hit the product
64-output cap; this is parity evidence, not a quality or EOS-pass claim.

The private host-link directory also contains `interactive-oracle-64.json`
(SHA-256 `53cebf6562c6395c03609ae34577c123f3a1dc0ebb49b1d4284eeb815923e7e6`)
with positions, input/output IDs and float logits CRC32 (big-endian serialization).
Regenerate with `run_trained_visitor_oracle.py ARCHIVE VISITOR TOKENIZER` from
the same directory as the builder: arguments are the retained `b-ecz4` root,
the exact host-link receipt directory, and the frozen tokenizer JSON. The
current cap64 link does not emit per-step logit CRCs. A later diagnostic link
must enable CRC logging without changing the 64-token cap, rebind its receipt,
and collect a fresh Guard/stack and ID/CRC trace only after separate admission.

### Guarded cap64 parity trace link (host only)

Source review found that the earlier visitor guarded-footprint figure was only
a budget calculation: the sustained benchmark arms and checks its heap/stack
canaries inside `run_case`, which the visitor never calls. The new trained
visitor arms these canaries once before the UI, verifies them before each reset
without shrinking the arena again, and checks them on each successful step.
The diagnostic checks them once more before freeing resident allocations.
`--trace-parity` adds prefill IDs, per-step input IDs and float-logit CRCs,
sampler outputs (including unrendered EOS), and guard/sample totals without
changing the 64-output UI cap.

The guarded diagnostic link is ROM
`d298308b34ec75daa0494fe4307204ced440d687a11c9c591170fa5d87a85f7d`,
ELF `7019932f1d19588902a5edd941dde10851a922b872d97e18ebcb0f13f403d193`,
in `Tensor64-Private/working/d640-visitor-parity64-guarded-20261118`.
Cart and alias gates passed; the payload is still the same 374,824-byte
tokenizer. The linked heap arena is 6,892,568 B with at most 6,101,440 B
usable at the strict peak limit. Neither live peak nor stack watermark was
measured. This diagnostic deliberately adds logging overhead; it is not a
throughput timing baseline.

The rebound `interactive-oracle-64.json` SHA-256 is
`906612abc5c3ca6b9cefc17ab5988ae5ee4bc992244c295567d029a28e34fe53`:
all three prompt and 192 ID/CRC records reproduce the previous host receipt.
`check_trained_visitor_trace.py LINK_IDENTITY ORACLE CAPTURE GUEST_LOG` is an
offline content checker. The admitted capture must supply ROM, ELF, verified
bank and raw log SHA-256 values in `CAPTURE` (`rom_sha256`, `elf_sha256`,
`bank_sha256`, `log_sha256`). The checker also rejects missing steps,
guard failures, peak/arena inconsistencies and bottom-edge stack results.
Tests cover CAP and EOS order plus corrupt traces using synthetic receipts.
This does not attest hardware, admit a runner, or bypass the physical hold.

The visitor checker also requires independent `--link-sha256`,
`--oracle-sha256`, and a predeclared zero-based `--prompt-index`.
For the retained guarded link, the link identity pin is
`45efb7b7431a913ebaac647e9706ed9a511e68e3928005c8a293052d8f2571ec`
and the oracle pin is `906612abc5c3ca6b9cefc17ab5988ae5ee4bc992244c295567d029a28e34fe53`.
Reference files must agree on the trained export, ELF/ROM and tokenizer.
This prevents the capture from selecting a different passing panel case
or substituting its own expected stream. The trained ready marker must
precede the chosen prompt; ordinary menu heartbeats before and after the
trace remain legal. Closure needs a newline-terminated capture and a stop
consistent with the frozen control ABI (EOS ID 1, never an earlier output).
UI redraw and guarded-step heap high-water are reported separately because
they sample different intervals. On invalid input the CLI exits 2 without
a receipt. The retained files and their ROM/ELF bytes were verified
offline; no guest trace was acquired and no live result is claimed.
