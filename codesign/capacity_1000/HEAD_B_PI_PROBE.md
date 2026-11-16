# b-7bk.8.17 head B streamed over PI (D640 E10 split ring, V=16384, console)
Flag --g3-head-b-pi: head B (528 KB) stays in cart ROM, 512-row records DMA'd per token into 2x33,024 B RDRAM buffer; default image unchanged.
ABBA c,h,h,c, each PASS 128/128 tokens + logit CRCs exact vs CPU oracle (ctl 991332a6, hbpi bcc8bbc3).
| | ctl | hbpi |
|---|---|---|
| phase ticks | 2,819,790,978 / 2,819,730,898 | 3,440,898,632 / 3,441,211,941 |
| ms/token (93.75 MHz) | 234.98 | 286.75 |
| RDRAM high-water | 7,533,936 | 6,547,312 (-986,624; 1.05 MB under 7,597,480) |
Delta +51.8 ms/token vs price table 27.5..45.2: RSP hides 0% (chain quiesced, per-record DMA wait, scan serial; cost is above the upper bound).
V=8K/12K (linear scaling of the measured delta, not built): +25.9 / +38.8 ms/token. Resident V=16384 exactness holds.
Earlier fails fixed: stream.transfers accounting (loads*2), scales are g-major in the record repack.

## Pass 4: price-table correction (no new ROM)
- The first comparison was V-mismatched: +51.8 ms is V=16384 (head B 1,056,768 B) but 27.5..45.2 is the V=8192 row (528,384 B). At V=16384 the table says 54.9 (obs rate) .. 90.3 (q1) ms; measured +51.8 is below it.
- Hidden vs the obs-rate PI price: 3.2 of 54.9 ms (5.8%). Scaled by bytes (HEAD_SCAN_PRICE.json measured_delta_ms_scaled): V=8K +25.9 (hides 1.6 of 27.5), V=12K +38.8 (hides 2.4 of 41.2). Not built at 8K/12K.
- head_pi.h already prefetches: DMA of record c+1 is issued before rsp_gemv of record c (2 slots, no quiesce between records). So there is no serial-DMA to remove; a deeper buffer cannot help a PI-bound loop (RSP scan 14.0 ms for V16K vs PI 54.9 ms).
- Perfect overlap would give delta ~= PI floor - RSP scan = 54.9 - 14.0 = ~41 ms at V16K; measured 51.8 leaves ~11 ms unattributed (per-record gaps, PI rate under quiesced chain, CPU unpack/epilogue ordering). Needs a stamped trace run to split; not run.
