# Resident paired-body codec experiment

This is a deliberately limited experimental probe, **not console-ready** and
not the requested full-command production-schedule probe. The production
paired-body instruction sequence from `g3_paired_pi_irq_probe` is preceded by
a scalar RSP tile decoder on every iteration. The IRQ chain alternates the
existing synthetic 883,328- and 495,360-byte PI reads; those transfers are
not the encoded weights and do not measure representation-specific PI bytes,
production ring ownership, RSPQ command overhead, or SP weight DMA. It is
not a substitute for the pending queued production codec implementation.

Format 0 is Q4 control; format 1 decodes the host top-seven/escape format and
has a per-tile raw-copy path; format 2 decodes packed Q3 back to centered Q4
codes (`2*q+8`). Inputs, scales and output checks use three deterministic
fixtures, one exercising the lossless raw fallback and two compressed. Each
fixture has four lengths, each measured idle/IRQ/IRQ/idle; the guest compares
all 32 output values to its integer oracle. The host verifier requires all 48
samples per ROM, checks Q4 and lossless CRCs match, and checks Q3's guest
oracle. PI interrupt and halt-poll overhead remain in the Count observation;
it is neither exclusive RSP service nor physical timing.

This resident probe reserves DMEM `0x000..0x3ff` for activation, scales,
output and constants, `0x400..0x7ff` for decoded weights,
`0x800..0xbff` for the encoded tile, and `0xc00..0xc10` for the codebook
and raw flag. No RSPQ state or concurrent SP DMA is present. Linked IMEM is
1176/1432/1304 bytes for Q4/lossless/Q3 respectively. The trained production
RSPQ overlay instead has only 256 free IMEM and 112 free DMEM bytes, so this
demonstration does not establish production fit or buffer leases.

Build from this directory with `make FORMAT=0`, `make FORMAT=1`, and
`make FORMAT=2`; targets `probe0.z64`, `probe1.z64`, and `probe2.z64` are
separate. Run `python3 run_ares.py --rom probe0.z64 --log ares0.log`, and
likewise for formats 1 and 2; then run
`python3 verify_logs.py ares0.log ares1.log ares2.log`. Ares establishes only
functional correctness of this probe, not hardware timing. Use private output
paths for ROMs and raw run logs.
