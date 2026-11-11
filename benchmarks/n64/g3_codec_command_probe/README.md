# Multi-group paired RSPQ codec experiment

This experimental probe executes the production paired batch GEMV body for
32 output rows and 1, 2, or 8 K groups per command, alongside an
interrupt-chained synthetic PI stream. Its overlay removes the legacy Run
command and is not a drop-in production overlay or a full ring schedule.

Q4 retains the production 1024-byte ping-pong input prefetch. Lossless and Q3
use immutable 1040-byte RDRAM slots per group: a 16-byte header contains a
big-endian payload length, raw flag and seven-byte codebook; the payload is
16-byte padded. The RSP DMAs the header into W1, then DMAs the variable-length
payload into W1+16 and decodes into W0. A raw fallback instead DMAs 1024 bytes
directly to W0. A group completes its GEMV before either buffer is reused;
compressed transfers are serialized, not overlapped with GEMV. The fixture
alternates distinct group inputs, two codebooks, a raw fallback and 768-byte Q3 payloads. This slot ABI is
experimental and is not the production matrix directory. Actual command words,
DMA setup, CPU enqueue, Count polling and PI ISR are included in wall
observations, which are not exclusive RSP service measurements.

The reduced overlays use IMEM 2336/2560/2472 bytes and DMEM 3984 bytes for
Q4/lossless/Q3. The trained overlay before decoder changes uses 3840/4096 IMEM
and 3984/4096 DMEM; removing Run here is not a production fit result. PI reads
alternate synthetic 883,328- and 495,360-byte payloads, not encoded records.
**Not console-ready**: actual encoded PI traffic, matrix directories, the
production overlapping multi-group pipeline and last-reader ring leases, SP
DMA overlap observations, and physical acceptance remain open.

Build with `make FORMAT=0`, `make FORMAT=1`, `make FORMAT=2`. Run Ares with
`python3 run_ares.py --rom probe0.z64 --log ares0.log` and likewise 1 and 2;
`python3 verify_logs.py ares0.log ares1.log ares2.log` verifies 144 samples per
format, Q4/lossless equality and Q3 against the guest integer oracle. Ares is
functional evidence, not console timing. Keep ROMs and logs in private storage.
