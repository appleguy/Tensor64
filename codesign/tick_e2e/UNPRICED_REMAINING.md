# Unpriced G3 kernel classes remaining
Source: `python -m codesign.tick_e2e.token_triage --expanded --overlap --conservative` vs `g3_unpriced_services.json`.
Reference 777.092 ms. Priced-only replay (diagnostic, not a lower bound) 824.143 ms. Conditional serial upper 1546.477 ms; gap to reference 769.385 ms.
Events 159983, priced 77716, unpriced 14121. graph_complete=false.
Remaining unpriced serial bound sum: 80.6 ms.
| rank | class | unpriced ev | priced ev | bound ticks | ms | share | cum |
|--|--|--|--|--|--|--|--|
| 1 | checked_ordered_add | 160 | 0 | 4688 | 16.00 | 19.8% | 19.8% |
| 2 | routed_residual_add | 20 | 0 | 36586 | 15.61 | 19.4% | 39.2% |
| 3 | sp_input_dma_activation | 6721 | 142 | 89 | 12.76 | 15.8% | 55.0% |
| 4 | sp_output_dma | 3908 | 320 | 89 | 7.42 | 9.2% | 64.2% |
| 5 | sd_usb | 1 | 0 | 315093 | 6.72 | 8.3% | 72.6% |
| 6 | cache_writeback | 326 | 160 | 800 | 5.56 | 6.9% | 79.5% |
| 7 | attention_finish | 20 | 0 | 8117 | 3.46 | 4.3% | 83.8% |
| 8 | kv_store | 10 | 0 | 14109 | 3.01 | 3.7% | 87.5% |
| 9 | engram_apply | 1 | 0 | 123234 | 2.63 | 3.3% | 90.8% |
| 10 | norm_quant | 1 | 40 | 85728 | 1.83 | 2.3% | 93.0% |
| 11 | sp_input_dma_attention_vector | 640 | 0 | 89 | 1.22 | 1.5% | 94.5% |
| 12 | cache_invalidate | 154 | 1080 | 200 | 0.66 | 0.8% | 95.3% |
| 13 | rsp_submit | 503 | 0 | 50 | 0.54 | 0.7% | 96.0% |
| 14 | cache_writeback_invalidate | 21 | 0 | 1000 | 0.45 | 0.6% | 96.6% |
| 15 | q6_to_float | 100 | 0 | 200 | 0.43 | 0.5% | 97.1% |
| 16 | sp_input_dma_sums | 183 | 0 | 89 | 0.35 | 0.4% | 97.5% |
| 17 | rsp_attention_vector_load | 320 | 0 | 50 | 0.34 | 0.4% | 97.9% |
| 18 | rsp_attention_result_init | 320 | 0 | 50 | 0.34 | 0.4% | 98.4% |
| 19 | unpack_dots | 103 | 480 | 150 | 0.33 | 0.4% | 98.8% |
| 20 | rsp_syncpoint_issue | 200 | 0 | 50 | 0.21 | 0.3% | 99.0% |
| 21 | unpack_and_scale | 40 | 0 | 200 | 0.17 | 0.2% | 99.3% |
| 22 | rsp_flush | 160 | 0 | 50 | 0.17 | 0.2% | 99.5% |
| 23 | cpu | 53 | 0 | 100 | 0.11 | 0.1% | 99.6% |
| 24 | counter_init_issue | 40 | 0 | 100 | 0.09 | 0.1% | 99.7% |
| 25 | counter_init_complete | 40 | 0 | 100 | 0.09 | 0.1% | 99.8% |
| 26 | rsp_command_done | 40 | 0 | 50 | 0.04 | 0.1% | 99.9% |
| 27 | quantized_input_snapshot | 20 | 0 | 100 | 0.04 | 0.1% | 99.9% |
| 28 | logits_conversion | 1 | 0 | 1000 | 0.02 | 0.0% | 99.9% |
| 29 | expert_address | 10 | 0 | 100 | 0.02 | 0.0% | 100.0% |
| 30 | trained_router | 1 | 0 | 500 | 0.01 | 0.0% | 100.0% |
| 31 | sampler_history | 1 | 0 | 100 | 0.00 | 0.0% | 100.0% |
| 32 | runtime_token_end | 1 | 0 | 100 | 0.00 | 0.0% | 100.0% |
| 33 | router_input | 1 | 0 | 100 | 0.00 | 0.0% | 100.0% |
| 34 | route_publish | 1 | 0 | 100 | 0.00 | 0.0% | 100.0% |
