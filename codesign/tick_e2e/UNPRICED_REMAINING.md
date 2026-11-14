# Unpriced G3 kernel classes remaining

Source: `python -m codesign.tick_e2e.token_triage --expanded --overlap --conservative` (pass 24) vs `g3_unpriced_services.json`.
Reference 777.092 ms. Priced-only replay (unpriced=0, diagnostic, not a lower bound) 794.083 ms. Conditional serial upper 1759.556 ms; gap to reference 982.464 ms.
Events 159983, priced 69775, unpriced 22062. graph_complete=false.

Contribution = supplied conservative bound ticks x unpriced events / 46875 kHz; classes sum 524.0 ms (serial charge; the replayed gap is 982.5 ms because the rest comes from overlapped/waiting charges). Share is of that sum.

| rank | class | unpriced ev | priced ev | bound ticks | ms | share | cum |
|--|--|--|--|--|--|--|--|
| 1 | ordered_softmax_quant | 160 | 0 | 37133 | 126.75 | 24.2% | 24.2% |
| 2 | step_embedding | 20 | 0 | 223434 | 95.33 | 18.2% | 42.4% |
| 3 | input_pi | 1 | 0 | 4349953 | 92.80 | 17.7% | 60.1% |
| 4 | rsp_attention_chunk | 7680 | 0 | 400 | 65.54 | 12.5% | 72.6% |
| 5 | activation_quant | 40 | 40 | 43554 | 37.17 | 7.1% | 79.7% |
| 6 | residual_add | 20 | 0 | 50523 | 21.56 | 4.1% | 83.8% |
| 7 | checked_ordered_add | 160 | 0 | 4688 | 16.00 | 3.1% | 86.9% |
| 8 | routed_residual_add | 20 | 0 | 36586 | 15.61 | 3.0% | 89.8% |
| 9 | sp_input_dma_activation | 6721 | 142 | 89 | 12.76 | 2.4% | 92.3% |
| 10 | rope | 20 | 0 | 27267 | 11.63 | 2.2% | 94.5% |
| 11 | sd_usb | 1 | 0 | 315093 | 6.72 | 1.3% | 95.8% |
| 12 | sp_output_dma | 2708 | 0 | 89 | 5.14 | 1.0% | 96.8% |
| 13 | cache_writeback | 206 | 0 | 800 | 3.52 | 0.7% | 97.4% |
| 14 | attention_finish | 20 | 0 | 8117 | 3.46 | 0.7% | 98.1% |
| 15 | kv_store | 10 | 0 | 14109 | 3.01 | 0.6% | 98.7% |
| 16 | engram_apply | 1 | 0 | 123234 | 2.63 | 0.5% | 99.2% |
| 17 | sp_input_dma_attention_vector | 640 | 0 | 89 | 1.22 | 0.2% | 99.4% |
| 18 | cache_invalidate | 103 | 0 | 200 | 0.44 | 0.1% | 99.5% |
| 19 | q6_to_float | 100 | 0 | 200 | 0.43 | 0.1% | 99.6% |
| 20 | sp_input_dma_sums | 183 | 0 | 89 | 0.35 | 0.1% | 99.6% |
| 21 | rsp_attention_vector_load | 320 | 0 | 50 | 0.34 | 0.1% | 99.7% |
| 22 | rsp_attention_result_init | 320 | 0 | 50 | 0.34 | 0.1% | 99.8% |
| 23 | unpack_dots | 103 | 0 | 150 | 0.33 | 0.1% | 99.8% |
| 24 | unpack_and_scale | 40 | 0 | 200 | 0.17 | 0.0% | 99.9% |
| 25 | rsp_flush | 160 | 0 | 50 | 0.17 | 0.0% | 99.9% |
| 26 | cpu | 52 | 0 | 100 | 0.11 | 0.0% | 99.9% |
| 27 | rsp_submit | 103 | 0 | 50 | 0.11 | 0.0% | 99.9% |
| 28 | counter_init_issue | 40 | 0 | 100 | 0.09 | 0.0% | 99.9% |
| 29 | counter_init_complete | 40 | 0 | 100 | 0.09 | 0.0% | 100.0% |
| 30 | rsp_command_done | 40 | 0 | 50 | 0.04 | 0.0% | 100.0% |
| 31 | quantized_input_snapshot | 20 | 0 | 100 | 0.04 | 0.0% | 100.0% |
| 32 | rsp_syncpoint_issue | 20 | 0 | 50 | 0.02 | 0.0% | 100.0% |
| 33 | logits_conversion | 1 | 0 | 1000 | 0.02 | 0.0% | 100.0% |
| 34 | expert_address | 10 | 0 | 100 | 0.02 | 0.0% | 100.0% |
| 35 | cache_writeback_invalidate | 1 | 0 | 1000 | 0.02 | 0.0% | 100.0% |
| 36 | trained_router | 1 | 0 | 500 | 0.01 | 0.0% | 100.0% |
| 37 | sampler_history | 1 | 0 | 100 | 0.00 | 0.0% | 100.0% |
| 38 | runtime_token_end | 1 | 0 | 100 | 0.00 | 0.0% | 100.0% |
| 39 | router_input | 1 | 0 | 100 | 0.00 | 0.0% | 100.0% |
| 40 | route_publish | 1 | 0 | 100 | 0.00 | 0.0% | 100.0% |

Top-5 (ordered_softmax_quant, step_embedding, input_pi, rsp_attention_chunk, activation_quant) cover ~80% of the serial charge; they are the console targets.
Their current bounds cite SPEED_PROFILE.md (full-runtime profile), not an isolated microbenchmark.
