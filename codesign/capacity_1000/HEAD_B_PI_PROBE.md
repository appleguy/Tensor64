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
