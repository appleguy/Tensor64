Incomplete: no remaining A/B arm reran; W680 3090 stayed occupied, so perf2, grouped_mm, combo, QAT-fused, pin comparison, and batch scaling remain unmeasured.
W680 GPU0 showed llama-perplexity PID 10740, 1774 MiB dedicated and 1,151,598,592 shared bytes at 0% util; not ours, left untouched; released lease l-xobtbr.
Prior fixed-seed baseline was 18,677/24,802/23,829/21,722 tok/s at steps 50/100/150/200; earlier QAT-fused partial reached steps 50/100/150 then safety-stopped.
Commit e9a2583b; focused unittest PASS 2/2, py_compile/Ruff PASS; GetLogicalProcessorInformationEx confirmed P 0-15/E 16-23, with --pin-p-cores opt-in in the launcher.
Next-difficulty: 4.0 GPU0 scorer conflicts with full-memory A/B; rerun when the card is clear or the process is explicitly authorized to stop.
