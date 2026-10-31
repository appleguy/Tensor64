# Route-locality probe: HOST build, UNCLEAN

This probe integrates the four-route fixture into an N64 guest. It places 1,200 distinct 8 KiB signed INT4 tiles (9,830,400 unique bytes) at ROM offset `0x300000` in a 16 MiB image. The existing mailbox begins at `0x200000`; the reserved mutable capture span is `[0x200000, 0x202000)` so four compact rows fit while preserving the mailbox region. Grouped and interleaved traces visit the same route/tile pairs exactly once. Each trace runs in serial PI/RSP and two-buffer PI/RSP overlap modes, for four matched conditions.

The guest uses the existing Q6 RSP kernel, verifies every tile against per-tile hashes from the independent Python scalar oracle, and emits one compact row per mode after each timed interval. The rows include route-order hash, output hash, PI wait, RSP span and exact tile counts. Traces are prescribed memory-access orders; they are not live router decisions. This is synthetic independent tile work, not causal language-model execution or a trained model. Timing must remain labelled EMU or PHYS, never HOST.

Build to a new private directory:

```sh
python3 benchmarks/n64/route_locality_fixture_v1/build.py \
  --output /Volumes/NVM/Tensor64-Private/working/route-locality/<new-run-dir>
```

The builder is create-only and stops on MIPS build failure, unexpected memory layout, payload discontinuity, or source/ROM pin errors. It produces a HOST manifest and ROM. For Ares, build either the separately labelled 8-tile smoke or a full 1,200-tile functional run. Both use the same guest and RSP kernel but write their compact result to the emulated save image. The full run covers every unique tile and both route orders; neither build supplies physical timing:

```sh
python3 benchmarks/n64/route_locality_fixture_v1/build.py \
  --ares-smoke --output /Volumes/NVM/Tensor64-Private/working/route-locality/<new-ares-run-dir>

python3 benchmarks/n64/route_locality_fixture_v1/build.py \
  --ares-full-smoke --output /Volumes/NVM/Tensor64-Private/working/route-locality/<new-full-ares-run-dir>
```

The eight-tile ROM does not validate the full footprint. The full-footprint Ares ROM remains EMU evidence and must not be used for physical timing. Verify either Ares SRAM image with `--capture <run-dir>/route_locality.ram` after Ares exits.

Offline build verification:

```sh
python3 benchmarks/n64/route_locality_fixture_v1/verify.py --build <build-dir>
```

After an emulator or physical run, pass the captured guest log. For a physical run, pass exact ROM readback; the verifier checks all bytes outside the reserved 8 KiB capture span and validates the four raw rows, build ID and PI state restoration:

```sh
python3 benchmarks/n64/route_locality_fixture_v1/verify.py \
  --build <build-dir> --guest-log <captured-log> --rom-readback <rom-readback.bin>
```

The verifier does not access the console. A host build or Ares result is not physical execution evidence. Physical use requires the Lead's current routed run, the shared SC64 session lock, exact ROM and helper pins, private raw capture, and park/restore verification. Do not reset, power-cycle, reseat, or write firmware/bootloader/flash/SD as part of this probe.

Run fixture and integration contract checks with:

```sh
python3 -m unittest discover -s benchmarks/n64/route_locality_fixture_v1 -p 'test_*.py' -v
```
