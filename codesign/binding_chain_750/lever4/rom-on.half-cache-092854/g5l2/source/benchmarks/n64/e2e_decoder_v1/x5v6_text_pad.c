/* Opt-in I-cache layout pad (builder --text-pad BYTES, Makefile X5V6_TEXT_PAD). Linked between main.o and e2e_core.o so
 * the 4 KiB-aligned e2e_core kernels can move by a whole 16 KiB I-cache multiple when main.o grows; never executed.
 * Why: P3's +0xA80 B of main.o code moved them +4 KiB and put t64_quantize_act's loop on lrintf's I-cache lines
 * (+1.0 ms per pass, MEASURED-PHYS trace 20261022T170934Z_P3_r1 vs P2G). */
#ifndef X5V6_TEXT_PAD
#error "X5V6_TEXT_PAD (bytes) is required"
#endif
__attribute__((section(".text.x5v6_text_pad"), aligned(32), used)) const unsigned char x5v6_text_pad[X5V6_TEXT_PAD] = {1};
