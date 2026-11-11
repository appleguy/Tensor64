# Single-group paired RSPQ codec experiment

This experimental probe executes the production paired **batch** GEMV body
with RSPQ commands, SP input/output DMA and a concurrent interrupt-chained
synthetic PI stream. It supports exactly one 32-row by 64-column group per
command. The copy of the overlay removes the unused legacy Run command to
make room for scalar decoders. This is not a drop-in production overlay, a
multi-group pipeline, or the requested full two-visit ring schedule.

The host initializes an immutable 1024-byte command-weight buffer until the
syncpoint. Format 0 DMAs it into W0. Formats 1 and 2 DMA a zero-padded encoded
tile into W1, wait for SP DMA, then decode into W0 before the paired GEMV
body reads it. The lossless raw flag selects a full copy from W1 to W0. W1
cannot be reused until decoding ends; W0 cannot be reused until GEMV has read
it. Output is written through SP DMA; the next overlay command runs only
after the previous output DMA is fenced. No multi-group prefetch runs in this
probe. Activations, four scales and one activation sum use the production
batch cache and command state. All formats request a 1024-byte weight SP DMA;
therefore the encoded sizes here do not represent compressed SP or PI traffic.
The two compressed fixtures use different matrix codebooks, carried in the
last eight bytes of the fixed 1024-byte input slot; the matrix directory ABI
is not yet integrated. Compressed payloads use at most 1008 aligned bytes,
so this slot leaves room for the seven-byte codebook. A separate 1024-byte
fixture exercises the raw fallback; Q3 uses 768 encoded bytes. Actual RSPQ
command words, DMA setup, CPU enqueue, Count polling, PI ISR and other observer
overheads are included in wall observations, which are not exclusive RSP
service measurements.

The linked reduced overlays use IMEM 2336/2616/2456 bytes and DMEM
3984/3984/3984 bytes for Q4/lossless/Q3. The full trained overlay is
3840/4096 IMEM and 3984/4096 DMEM before decoder changes; removing its Run
command here is not a production fit result. The PI reads alternate synthetic
883,328- and 495,360-byte payloads; encoded bytes are not the PI source.
**Not console-ready**: production two-loop buffer ownership, actual variable
encoded PI loads, full matrix boundaries, SP DMA overlap observations and
physical acceptance remain open.

Build with `make FORMAT=0`, `make FORMAT=1`, `make FORMAT=2`. Run Ares with
`python3 run_ares.py --rom probe0.z64 --log ares0.log` and likewise 1 and 2;
`python3 verify_logs.py ares0.log ares1.log ares2.log` verifies all 48 samples
per format, Q4/lossless equality and Q3 against the guest integer oracle. Ares
is functional evidence, not a source of console timing. Keep ROMs and logs
in private storage.
