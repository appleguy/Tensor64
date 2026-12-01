# SCO-175 — Engram-v2 sector/deadline replay

**HOST implementation, ANALYTIC schedules, PHYS-source service samples. UNCLEAN.**
The token IDs and row values are public deterministic fixtures. No corpus,
checkpoint, training, scoring, GPU, console, device lock, upload or SD-device write
was used. HOST build success is not physical execution, correctness or throughput.

`report.md` gives the findings; `LEAD_RECIPE.md` is the nonexecuted physical handoff.
All writes for this task are inside this directory. `inputs/` freezes the exact
source bytes read from the canonical project and SCO-155 advice. Their provenance
is in `generated/source_manifest.json`.

## Reproduce on a host

Python 3 standard library and a C11 compiler suffice for the principal replay.
Run from this directory; these commands access files only:

```sh
python3 replay.py generate --canonical inputs --out generated
cc -std=c11 -O2 -Wall -Wextra -Werror packet_verify.c -o packet_verify
python3 -m unittest -v test_replay.py
./packet_verify generated/naive34.packet generated/naive34.sectors
./packet_verify generated/packed15.packet generated/packed15.sectors
python3 service_replay.py
python3 -m unittest -v test_playback.py
python3 make_artifact_manifest.py
python3 make_review_bundle.py
```

The last test compiles the playback ROM C source against file-backed HOST stubs
with ASan/UBSan. Its ticks are fabricated; it is not an emulator or hardware test.
It tests all four branches plus data corruption, missing completion and wrong CRC
rejection. To re-extract the original private numeric service evidence locally,
use `python3 service_replay.py --extract`; the saved extraction suffices elsewhere.
The 200 recorded samples are never cycled. Scenario reuse does not increase n.

Optional direct canonical `engram_v2_indices` parity needs CPU PyTorch:

```sh
PYTHONDONTWRITEBYTECODE=1 ../.sco140-venv/bin/python verify_torch_indices.py
```

The dependency-free parity tests execute only selected pure scalar functions
from frozen source ASTs. They do not import a model or load a checkpoint.

One custom service-demand scenario (all times below are **abstract units**):

```sh
python3 replay.py run --fixture changing --layout packed15 --cache 8 \
  --bram 1 --row-slots 1 --batch 1 --period 32 --slack 8 --out custom_replay
```

Use `--late` to retain the consumer-triggered serial fallback, `--warm` to retain
the bounded cache state left by one full prior fixture pass, or `--batch 16` for
sixteen token offers at a release boundary. Actual admission can be later and is
recorded separately from token availability. A one-token controller queue applies
backpressure to the trace producer; future descriptors are not stored in RDRAM.

## Artifact map

- `generated/{naive34,packed15}.trace.jsonl`: 1,024 token offers each, eight exact
  hash rows per token, sector spans and row hashes, assumed earliest enqueue and
  consumer deadline; SHA-256 bound by the artifact manifest.
- `generated/*.sectors`: sparse **container**, magic `N3SECT01`, big-endian
  version/count then sorted `(u32 LBA, 512 bytes)` records. It is **not** a raw disk
  image and must never be passed to a disk writer.
- `generated/*.packet`: big-endian `N3PCKT01` version/layout/vocabulary/fixture/
  token/row counts, eight row counts, eight table-base LBAs; per token five u32s
  (fixture, position, ID, release, deadline); eight records of four u32s (table,
  row, LBA, offset) plus 34 expected bytes. No native struct serialization.
- `generated/demand.csv`, `demand_results.json`: 480 bounded replay cases.
- `generated/events/*.jsonl.gz`: deterministic compressed enqueue, cache, SD,
  copy, row-ready and consumer events; chronological sort, stable ties.
- `generated/service_samples.json`: numeric extraction of original PHYS samples;
  `service_replay_results.json`: 128 HOST replays with assumed 8/40 ms deadlines.
- `generated/long_domain_intervals.json`: separately reconstructed full-layer PI
  intervals, including the original leading unmatched SD completion.
- `generated/tail_domain_metadata.json`: tail-probe summaries only. Histograms
  and top samples cannot be converted into an ordered request trace.
- `generated/source_manifest.json`, `generated/artifact_manifest.json`,
  `generated/rom_manifest.json`, `rom_build/*/*.z64`: source and output hashes,
  plus four native HOST builds with ELF/toolchain/fixture pins; no PHYS/EMU
  execution or admission.
- `n3_review_bundle.zip`: compact Lead review attachment. It includes summary
  traces, validators, source/ROM hash manifests, packets and four HOST ROMs; it
  omits source snapshots and per-scenario event shards, whose hashes remain in
  the committed manifests. No private raw capture is included.
- `verify_capture.py`: strict future playback parser; checks framing, exact read
  order, row CRCs, deadlines and exposed service. PHYS provenance is separate.

## Model limits

Rows retain exact `(order, head, prime-sized row index)` identity across layouts.
Row bytes are SHA-256-derived signed INT4 nibbles (low nibble first) followed by a
positive big-endian FP16 scale. These are not trained row values. Both layouts
start each table on a sector boundary after LBA8192; this declared exporter layout
is not a claim about an existing trained SD image. `naive34` has table-tail sector
padding; `packed15` has two padding bytes per full sector.

The capacity sweep counts cache payload, sector staging and 272-byte row buffers.
Descriptor/cache-tag/guard/code/stack/other-model allocations are additional. It
does not prove a whole-model RDRAM fit. Coalescing only combines adjacent missing
sectors for the current known token. One SD command is in flight. Rows are eagerly
scattered before a sector can be evicted; row slots remain held until consumption.
No speculative future generated token, free CPU work, free SD/PI overlap, or
unbounded cache is assumed. Abstract unit service deliberately omits unmeasured
CPU/command-setup costs and reports demand without seconds.

The Arch-A consumer is after effective step zero. Its actual timestamp is absent
from the supplied evidence, so all replay deadlines remain declared assumptions.
The short-BRAM replay includes one measured 64 KiB weight DMA per sector; the
serial service replay has no weight DMA. Their row-ready times are different
schedules, not an equal-work speed comparison. No model-quality or clean-data
claim follows from any cache hit or byte saving.
