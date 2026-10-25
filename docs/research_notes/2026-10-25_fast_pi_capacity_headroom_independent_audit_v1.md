# Independent fast-PI capacity and headroom arithmetic audit (2026-10-25)

**Scope:** stdlib arithmetic from public repo constants and the immutable candidate CSV. No import or execution of the event simulator, no new GPU/console work, no private capture reads. Decimal MB = 10^6 B; MiB = 2^20 B. Evidence labels: ANALYTIC, SIM-TICK, PHYS, SOURCE-DERIVED, HYPOTHESIS. Physical timing reported from cited repo notes, never recreated.

## Verdict table: all numbered capacity/headroom assertions

| ID | Source | Original value | Independent result / limit | Verdict | Evidence |
|---|---|---|---|---|---|
|P01.3.1344.wall|capacity §1 table|524 ms|523.957877 ms; 1.908550 tok/s|MATCH-CSV, SIM NOT RE-RUN|SIM-TICK CSV readback|
|P02.3.1344.params|capacity §1 table|23.1M|23.134208M|CONFIRMED|ANALYTIC from independent tensor geometry|
|P03.3.1344.rdram|capacity §1 table|strict|strict (7,273,984 B)|CONFIRMED|ANALYTIC comparison against strict/stretched ceilings|
|P04.3.1344.binding|capacity §1, §2|compute-bound|PI 427.775; CPU+RSP 517.474; RSP alone 297.160 ms|QUALIFY|SIM-TICK occupancy readback; not an independent simulator reproduction|
|P01.4.1344.wall|capacity §1 table|680 ms|680.060992 ms; 1.470456 tok/s|MATCH-CSV, SIM NOT RE-RUN|SIM-TICK CSV readback|
|P02.4.1344.params|capacity §1 table|29.4M|29.360128M|CONFIRMED|ANALYTIC from independent tensor geometry|
|P03.4.1344.rdram|capacity §1 table|strict|strict (7,364,432 B)|CONFIRMED|ANALYTIC comparison against strict/stretched ceilings|
|P04.4.1344.binding|capacity §1, §2|compute-bound|PI 570.289; CPU+RSP 673.662; RSP alone 384.381 ms|QUALIFY|SIM-TICK occupancy readback; not an independent simulator reproduction|
|P01.4.1600.wall|capacity §1 table|746 ms|745.859104 ms; 1.340736 tok/s|MATCH-CSV, SIM NOT RE-RUN|SIM-TICK CSV readback|
|P02.4.1600.params|capacity §1 table|32.5M|32.505856M|CONFIRMED|ANALYTIC from independent tensor geometry|
|P03.4.1600.rdram|capacity §1 table|stretch|stretch (7,958,864 B)|CONFIRMED|ANALYTIC comparison against strict/stretched ceilings|
|P04.4.1600.binding|capacity §1, §2|compute-bound|PI 652.251; CPU+RSP 739.461; RSP alone 432.642 ms|QUALIFY|SIM-TICK occupancy readback; not an independent simulator reproduction|
|P01.5.1344.wall|capacity §1 table|836 ms|836.201035 ms; 1.195885 tok/s|MATCH-CSV, SIM NOT RE-RUN|SIM-TICK CSV readback|
|P02.5.1344.params|capacity §1 table|35.6M|35.586048M|CONFIRMED|ANALYTIC from independent tensor geometry|
|P03.5.1344.rdram|capacity §1 table|strict|strict (7,454,880 B)|CONFIRMED|ANALYTIC comparison against strict/stretched ceilings|
|P04.5.1344.binding|capacity §1, §2|compute-bound|PI 712.805; CPU+RSP 829.885; RSP alone 471.587 ms|QUALIFY|SIM-TICK occupancy readback; not an independent simulator reproduction|
|P01.5.1600.wall|capacity §1 table|918 ms|918.444960 ms; 1.088797 tok/s|MATCH-CSV, SIM NOT RE-RUN|SIM-TICK CSV readback|
|P02.5.1600.params|capacity §1 table|39.5M|39.518208M|CONFIRMED|ANALYTIC from independent tensor geometry|
|P03.5.1600.rdram|capacity §1 table|stretch|stretch (8,049,312 B)|CONFIRMED|ANALYTIC comparison against strict/stretched ceilings|
|P04.5.1600.binding|capacity §1, §2|compute-bound|PI 815.249; CPU+RSP 912.129; RSP alone 531.912 ms|QUALIFY|SIM-TICK occupancy readback; not an independent simulator reproduction|
|P01.6.1344.wall|capacity §1 table|992 ms|992.303541 ms; 1.007756 tok/s|MATCH-CSV, SIM NOT RE-RUN|SIM-TICK CSV readback|
|P02.6.1344.params|capacity §1 table|41.8M|41.811968M|CONFIRMED|ANALYTIC from independent tensor geometry|
|P03.6.1344.rdram|capacity §1 table|strict|strict (7,545,328 B)|CONFIRMED|ANALYTIC comparison against strict/stretched ceilings|
|P04.6.1344.binding|capacity §1, §2|compute-bound|PI 855.321; CPU+RSP 986.073; RSP alone 558.808 ms|QUALIFY|SIM-TICK occupancy readback; not an independent simulator reproduction|
|P05.g4f1792|capacity §1|refused > stretch|8,404,688 > 8,357,228 B|CONFIRMED|ANALYTIC standalone builder memory formula|
|P06.g5-PHYS-v-SIM|capacity §1|835.4 vs 836.2|835.4 vs 836.201; error +0.801 ms|CONFIRMED ARITHMETIC; PHYS SOURCE NOT RE-RUN|PHYS-note value against SIM-TICK CSV|
|P07.Engram-hold|capacity §1|836 vs none unspecified|hold 836.201; no-hold 822.460; delta 13.741 ms|CONFIRMED CSV DIFFERENCE|SIM-TICK distinct scenarios|
|P08.baseline-split|capacity §1, §2|CPU 358 + RSP 472; PI 713; SD 7|CPU 358.298, RSP 471.587, PI 712.805, SD 6.740|MATCH-CSV; MISLEADING IF ADDED|SIM-TICK overlapping resource spans|
|P09.1.314x|capacity §1|PI x1.314|19.462/1.314 = 14.811 MB/s implicit reference|UNVERIFIED|Prior PHYS control must be named, raw not available in permitted scope|
|P10.quality-groups|capacity §1|-.026 / -.052 / +.002; MoE -.031; Engram -.033|Training measurements not represented in cited CSV|UNVERIFIED|Need host-training run artifact; no GPU work performed|
|P10a.speedup-anchor|capacity §1|physical 1.314x PI speedup|Independent earlier control trial needed to reproduce original ratio, source note only|UNVERIFIED PHYS|No new console access|
|P10b.frozen-heldout|capacity §1|simulator predicted 836.2/822.5 pre-run|CSV hold 836.201, no-hold 822.460; freeze history not reproduced|MATCH-CSV; REGISTRY UNVERIFIED|Frozen registry not edited|
|P10c.A2|capacity §1 §3|A2 router ~911.1 ->855.5, 55.6 saved|Difference arithmetic holds; A2 fast-PI build and gate not independently run|HYPOTHESIS / UNVERIFIED PHYS|SIM-TICK router projection|
|P10d.ares-profile|capacity §3 L4|0.54 VU ops/cycle and 14.6% stalls|Ares profiler raw profile not rescored; not PHYS|UNVERIFIED EMU|Ares finding, not measured console|
|P10e.F1600|capacity §1|FFN F1600 stretch tier|G4 7,958,864 B; G5 8,049,312 B vs 7,597,480 strict and 8,357,228 stretch|CONFIRMED GEOMETRY, UNBUILT|ANALYTIC|
|P11.entry|capacity §2 L1|34 B row, 15/512 sector|34 B/row; 15*34=510/512 B|CONFIRMED|ANALYTIC|
|P12.Engram1x|capacity §2|134 MB table|134,227,968 B=134.228 MB|CONFIRMED|ANALYTIC slot128, excluding SD prefix|
|P13.Engram12x-slot|capacity §2|~1.6 GB table|1,610,698,752 B=1.611 GB|CONFIRMED|ANALYTIC slot128, excluding SD prefix|
|P14.Engram12x-packed|capacity §2|~434 MB packed|table 429,520,896 B; +4 MiB prefix = 433,715,200 B=433.715 MB|CONFIRMED WITH PREFIX EXPLICIT|ANALYTIC|
|P15.lookups|capacity §2|8 SD reads/token|2 orders * 4 heads=8 sectors; 4,096 B/token|CONFIRMED GEOMETRY; TIMING UNVERIFIED|ANALYTIC, fixed lookup pattern|
|P16.Engram-parameter-increment|capacity §3 L1|+~700M|1x 67,112,448, 12x 805,349,376, delta 738,236,928 (+738M)|QUALIFY|ANALYTIC|
|P17.RDRAM-stretch|capacity §2|+10%|strict 7,597,480 *1.1 = 8,357,228 B|CONFIRMED|ANALYTIC|
|P18.RSP10pct|capacity §3 L4|-47 ms|0.10*471.587=47.159 ms, exposed reduction not independently predicted|HYPOTHESIS BOUND|ANALYTIC 10% of SIM-TICK busy only|
|P19.router-fast|capacity §3 L3|911.1 -> 855.5, -55.6|55.6 ms|CONFIRMED SUBTRACTION, SIM UNVERIFIED|Source router sim, unrun here|
|P20.W7|capacity §3 L2|-38.6 at 430, up to -120|No independent W7 trace in the notes|HYPOTHESIS / UNVERIFIED|No new latency predicted|
|P21.G4-1.5|capacity §4|680 is 13 ms over|+13.394 ms vs exact 666.667 ms/token|CONFIRMED|ANALYTIC|
|P22.G5-1.2|capacity §4|911 -> ~856|911-55.6=855.4 ms; router case not same as dense|CONFIRMED ARITHMETIC; HYPOTHESIS|Router overlap untested|
|P23.G6-1.0|capacity §4|992 ms/1.008 tok/s|992.304 ms / 1.00776 tok/s|MATCH-CSV (EXTRAPOLATED)|SIM-TICK not hardware, no check|
|P24.G6-ROM|capacity §4|19.3 MB; ~45 MB left|19.322 MB = 18.427 MiB; 47.656 MB = 45.448 MiB free|DISCREPANCY: MB vs MiB|ANALYTIC from 64 MiB minus 128 KiB save reserve|
|P25.G6-MoE-params|capacity §4|~42M trunk +~90M experts +~805M => .94B|shared trunk 30,015,488; expert 82,575,360; router 43,008; Engram 805,349,376; total 917,983,232=0.918B|DISCREPANCY: DENSE TRUNK DOUBLE-COUNT|ANALYTIC replaces dense F1344 with shared F704|
|P26.G6-E7-fit|capacity §4|E~7 Fe640 fit cart|analytical bare record model shared 10,599,936 B, experts 41,610,240 B, plus 2,761,920 B prefix; ignores asset gaps|HYPOTHESIS / BUILD-UNVERIFIED|No G6 MoE ROM proof|
|P27.perpack-cost|capacity §1 + 2026-10-24 update|omitted in 836.201 SIM|+36.689 ms/token PHYS paired ABBA G5; PHYS control ~839.309, checked ~875.998|DISCREPANCY: OMISSION; UPDATE NOTE|PHYS console integration note; no portable correction|
|P28.RSP-DMA|capacity §2 + 2026-10-24 update|unpriced in old split|blocking 68.5-68.7 clk/tile, async saves 22.5, residual ~59; cannot sum as improvements|QUALIFY; OPEN|PHYS probe notes; SIM not refit|
|H01.fast-PI|headroom title & §Table|19.46 MB/s|19.462 MB/s = 18.560 MiB/s|CONFIRMED CONVERSION; PHYS REPORTED|PHYS source note|
|H02.PGS|headroom §Table|PGS 11-15 19.458-19.462; PGS 10..4 19.437,19.390,19.325,19.166,18.954,18.487,17.646|Reported monotonic values; capture not re-read|UNVERIFIED PHYS; CONSISTENT ORDER|PHYS note values only|
|H03.LAT|headroom §Table|LAT 5,4,3 all 19.462|Reported equal; no independent raw Count samples|UNVERIFIED PHYS|PHYS note values only|
|H04.5cycle-error|headroom §Table|1387 errors/32 MiB; 1.7e-4 per 32-bit word|0.0001653 per 32-bit word|CONFIRMED FRACTION; PHYS REPORTED|ANALYTIC denominator|
|H05.strobe-roof|headroom §Table|6*16ns/16-bit word -> 20.83 MB/s|20.833333 MB/s (decimal)|CONFIRMED|ANALYTIC|
|H06.strobe-util|headroom §Table|19.46 is 93.4% ideal|93.418% / loss 6.582% of ideal|CONFIRMED|ANALYTIC|
|H07.overhead-ticks|headroom §Table|631196-589824 Count ticks/256KiB ->13.8us/4KiB|13.7907 us/4KiB|CONFIRMED|ANALYTIC Count 46.875MHz|
|H08.control-ticks|headroom §Table|828951 vs 786432|delta 42,519 Count ticks; 14.1730 us/4KiB|DISCREPANCY: CONTROL NOT 13.8us|ANALYTIC, 256KiB grouping assumed|
|H09.real-speedup|headroom §Reading|5 vs 6 cycle (+20%, 23.0 MB/s)|(23.003/19.462-1)*100=18.194% actual; ideal strobe-only +20%|DISCREPANCY: 20% ONLY IDEAL|ANALYTIC|
|H10.ideal-recovery|headroom §Reading|remaining +7%|(20.833/19.462-1)*100=7.046% throughput potential|CONFIRMED CONDITIONAL UPPER BOUND|ANALYTIC|
|H11.RLS.pwd4.rls0|headroom §RLS|80,800,920 ticks|19.465917 MB/s (32 MiB / Count sec)|CONFIRMED COUNT ARITHMETIC; PHYS SOURCE REPORTED|ANALYTIC ticks-to-seconds|
|H11.RLS.pwd4.rls1|headroom §RLS|93,965,131 ticks|16.738805 MB/s (32 MiB / Count sec)|CONFIRMED COUNT ARITHMETIC; PHYS SOURCE REPORTED|ANALYTIC ticks-to-seconds|
|H11.RLS.pwd4.rls2|headroom §RLS|106,080,148 ticks|14.827129 MB/s (32 MiB / Count sec)|CONFIRMED COUNT ARITHMETIC; PHYS SOURCE REPORTED|ANALYTIC ticks-to-seconds|
|H11.RLS.pwd4.rls3|headroom §RLS|118,951,310 ticks|13.222755 MB/s (32 MiB / Count sec)|CONFIRMED COUNT ARITHMETIC; PHYS SOURCE REPORTED|ANALYTIC ticks-to-seconds|
|H11.RLS.pwd5.rls0|headroom §RLS|93,964,779 ticks|16.738868 MB/s (32 MiB / Count sec)|CONFIRMED COUNT ARITHMETIC; PHYS SOURCE REPORTED|ANALYTIC ticks-to-seconds|
|H11.RLS.pwd5.rls1|headroom §RLS|106,080,141 ticks|14.827130 MB/s (32 MiB / Count sec)|CONFIRMED COUNT ARITHMETIC; PHYS SOURCE REPORTED|ANALYTIC ticks-to-seconds|
|H11.RLS.pwd5.rls2|headroom §RLS|118,955,466 ticks|13.222293 MB/s (32 MiB / Count sec)|CONFIRMED COUNT ARITHMETIC; PHYS SOURCE REPORTED|ANALYTIC ticks-to-seconds|
|H11.RLS.pwd5.rls3|headroom §RLS|131,199,256 ticks|11.988361 MB/s (32 MiB / Count sec)|CONFIRMED COUNT ARITHMETIC; PHYS SOURCE REPORTED|ANALYTIC ticks-to-seconds|
|H12.RLS-interchange|headroom §RLS|all equivalent PWD+RLS pairs within .001%|PWD4/RLS1 vs PWD5/RLS0 0.000375%; PWD4/RLS2 vs PWD5/RLS1 0.000007%; PWD4/RLS3 vs PWD5/RLS2 0.003494%|DISCREPANCY: THIRD PAIR OUTSIDE BOUND|ANALYTIC|
|H12b.RLS-one-cycle|headroom §RLS|every RLS increment exactly one cycle/word|ideal extra 12,582,912 ticks; observed deviations min -3.72% max +4.62%|DISCREPANCY: ONLY APPROXIMATE|ANALYTIC 16-bit words * CP0/PI clock ratio|
|H13.FIFO-depth|headroom §Addendum|4 x 16-bit FIFO words|Pinned RTL source locators recorded, not physically probed|SOURCE-DERIVED ONLY|SC64 branch notes; snapshot not recompared|
|H14.gateware|headroom §Table|2 FF stages, 100MHz ~30-40ns valid delay|Plausible RTL cycle budget, no capture of cart data-valid phase|SOURCE-DERIVED / UNVERIFIED PHYS|SC64 pinned snapshot, no FPGA changes|
|H15.refresh|headroom §Addendum|<=60ns/7812.5ns=0.77%|0.7680%|CONFIRMED CONDITIONAL MODEL|ANALYTIC worst-case bound|
|H16.row-change|headroom §Addendum|<=60ns/98us=0.06%|0.0610% at ideal 20.83 MB/s|CONFIRMED CONDITIONAL MODEL|ANALYTIC|
|H17.residual|headroom §Addendum|<=0.83%, residual ~5.8%|(6.582 - 0.829)% of ideal|CONFIRMED CONDITIONAL; NON-ISOLATED|ANALYTIC, independent cause not measured|
|H18.PGS-LAT-DMA-scope|headroom §Reading|stock PI settings optimum; no other lever|Only measured sweep settings; offsets and interference not exhausted|QUALIFY|PHYS scope not global optimum|
|H19a.lat2|headroom §Table|LAT 2 <=4 ticks per 64 KiB, 1-2 bad words per 32 MiB|No raw LAT2 series in accessible cited notes|UNVERIFIED PHYS|Reported source count only|
|H19b.pwd3|headroom §Table|PWD3 RLS1 500 bad words; 10-22 other errors|No raw bit-error rows read|UNVERIFIED PHYS|Reported source count only|
|H19c.dom1-set|headroom §Addendum|11 RLS set-R configs and 29 expected set-S|Eight PWD4/5 cells visible in this table; three other configs not tabulated|INCOMPLETE TABLE / UNVERIFIED RAW|Repo note not raw capture|
|H19d.FIFO-rate|headroom §Addendum|FIFO 4 x 16b, SDRAM 100 MHz, 2 KiB row|Source-derived controller parameters, not a valid end-to-end latency extrapolation|SOURCE-DERIVED ONLY|Hardware source not reread|
|H19.soak|headroom §Reading|1.9 GiB and zero errors|Cited external physical session not re-read|UNVERIFIED PHYS|No private assets opened|

**Claims tracked:** 84; **discrepancy/omission:** 7; **confirmed or algebra-checked:** 42; others explicitly bounded, extrapolated, source-reported or unverified.

## Architecture decision

- **G5/fast PI model:** frozen candidate CSV SIM-TICK hold = 836.201 ms/token, without SD hold = 822.460; their 13.741 ms difference is a scenario difference, not the 6.740 ms busy SD time. The PHYS pair after check: baseline mean 839.309 ms, integrity-check mean 875.998 ms, difference +36.689 ms/token. Do NOT add PHYS +36.689 to other SIM rows as if it were a measured candidate result.
- **Critical path:** SIM-TICK G5 resource occupancy PI 712.805 ms, CPU 358.298, RSP 471.587. CPU+RSP = 829.885 ms, greater than PI 712.805; PI overlaps compute. The CSV's single-resource `binding_resource=RSP` is not a proof that isolated RSP busy exceeds PI; it does not.
- **Engram:** 1x 67,112,448 params, 12x 805,349,376, gain 738,236,928. 12x packed image 433,715,200 B (includes 4 MiB SD prefix), 12x slot128 table 1,610,698,752 B without prefix; packed layout unproven on console.
- **G6 E7:** trunk after shared-FFN replacement 30,015,488, experts 82,575,360, router 43,008, 12x Engram 805,349,376, all 917,983,232 params. 0.918B, not a direct sum of dense 42M and extra experts. No G6 MoE build or quality validation.
- **PI headroom:** 19.462 MB/s is decimal; 20.833 MB/s is an ideal 6-cycle/16-bit-word strobe-only ceiling, not a realizable prediction; observed invalid 5-cycle 23.003 MB/s is +18.2%, not +20%, relative to valid baseline.
- **DMA / RSP:** source notes 2026-10-24_rsp_dma_hide_arms_physical_v1.md and 2026-10-24_rsp_residual_account_and_probe_design_v1.md give PHYS 22.5 clk/tile savings from asynchronous activation, PHYS 68.5 clk/tile if the activation DMA is eliminated, and ~59 clk/tile residual unexplained at the production stage. Alternative arms are NOT additive. Predict nothing new in ms/token from these numbers.

## Traceability and limits

- capacity §1-4: `docs/research_notes/2026-10-22_capacity_plan_v2_fast_pi.md`; static candidate rows: `docs/research_notes/2026-10-22_capacity_pareto_v4_dense_predict_6292411e.csv`; density and layout code examined but NOT invoked in this audit: `codesign/event_sim/capacity.py`, `codesign/event_sim/engram_capacity.py`.
- headroom §Table/§Reading/§Addendum: `docs/research_notes/2026-10-24_fast_pi_headroom_v1.md`. PHYS provenance is as recorded there, including the capture paths, not new verified raw counts.
- integrity PHYS: `docs/research_notes/2026-10-24_fast_pi_per_pack_check_integration_console_v1.md` §Console results; `docs/research_notes/2026-10-24_rsp_lane_sum_kernel_physical_v1.md` §Answer.
- Unknown: overlap under alternative geometries, G6 kernel tile/check scaling, packed15 CPU unpack cost, exact G6 MoE ROM USB gap/placement, RDRAM contention, RSP 59-clk residual, 12x Engram actual quality. Source-derived RTL timing does not prove faster correct stock gateware.

## RESULT

- Built stdlib-only independent recomputation, 12 local unit tests, and this 84-claim audit without opening private captures. Stated PHYS values remain source-reported unless a public repo artifact was independently checked.
- Test order: red stage A 6 failed/2 passed, red stage B 3 failed/9 passed; after note/test correction 12 passed. No event-simulator or physical-run timing was generated.
- Recommendation: use the 1x G5 physically checked integration as the timing anchor; keep unchecked dense/MoE G4/G6 and 12x Engram as architecture *hypotheses*, not 1.0-1.5 tok/s hardware commitments. Resolve the check scale and 59 clk/tile stage residual before finalizing.
- Still UNKNOWN: G4/G6 checked full-path throughput, G6 MoE placement/quality, packed15 extraction cost, per-stage contention and stock-gateware root cause.
STATUS: DONE
