# Unanswered Technical Questions

## SC64 / PI performance
1. What sustained N64-visible throughput does SC64 deliver for each practical PI LAT/PWD/PGS/RLS configuration?
2. How does throughput scale with DMA length?
3. What is the measurable penalty for crossing an SC64 2 KiB SDRAM row?
4. Can bank interleaving help, or does controller precharge policy remove the benefit?
5. How often does refresh become visible at N64 scale?
6. How do sequential and random ROM reads compare?
7. How does flash-backed extended ROM compare with SDRAM-backed ROM?

## N64 memory-system interaction
8. How much can PI DMA overlap with RSP execution?
9. How much can PI DMA overlap with CPU compute that stays cache-resident?
10. What happens when PI and SP DMA overlap?
11. What is the physical arbitration behavior among PI, SP, CPU, and RDRAM?
12. What RI timing parameters are software-configurable after boot?
13. What are the safest/aggressive RI timing sweeps?
14. Are there row/bank locality effects visible in N64 RDRAM?

## Cache/coherency
15. What exact cache maintenance is required before/after asynchronous PI DMA?
16. What is the measured cost of correct invalidate/writeback sequences?
17. Which odd-address/odd-length/cache-line-boundary transfers are valid and performant?

## SC64 host interaction
18. Does attached-but-idle USB alter PI timing measurably?
19. What overhead does one AUX exchange impose?
20. Does queued USB/SD DMA consume the first available PI transaction gap?
21. Can host traffic cause jitter without reducing average throughput?
22. What save-writeback behavior can interfere with long benchmarks?

## Reset/recovery
23. What exact reset/relaunch operations are available from the host?
24. Which assert NMI, console reset, cartridge reset, or FPGA reset?
25. Which SC64 configuration fields survive each reset?
26. Can a CPU hang be reliably recovered without physical power cycling?
27. Can crash state be preserved in SC64 SDRAM across the desired recovery path?
28. Is there any watchdog mechanism in SC64 firmware/gateware that can be repurposed?

## Revisions / physical hardware
29. Which SC64 PCB/FPGA/SDRAM revisions exist?
30. Are timing characteristics identical across revisions?
31. Which N64 motherboard/RDRAM revisions tolerate more aggressive PI timings?
32. Do RDRAM/silicon revisions change PI/RSP contention?
33. Which PAL/NTSC clock differences matter to Tensor64 timing normalization?
34. Are there thermal effects in sustained multi-minute PI/RSP workloads?

## Evidence gaps
35. What physical PI throughput measurements already exist in community test ROMs or forum archives?
36. Are there logic-analyzer captures of the N64 cartridge bus under DMA?
37. Are there deleted/archived SC64 discussions documenting undocumented timing or reset behavior?
38. Which emulator PI/RI models are timing-derived versus functional approximations?
