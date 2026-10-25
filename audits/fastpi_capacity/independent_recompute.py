"""Independent, stdlib-only fast-PI arithmetic and claim-by-claim audit.
Never imports the event simulator, runs a ROM, or opens private assets.
Usage: python3 audits/fastpi_capacity/independent_recompute.py > AUDIT.md
"""
from csv import DictReader
from math import ceil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "docs/research_notes/2026-10-22_capacity_pareto_v4_dense_predict_6292411e.csv"
records = list(DictReader(CSV.open(newline="")))
checks = []

def claim(identifier, source, stated, recomputed, verdict, evidence):
    checks.append((identifier, source, str(stated), str(recomputed), verdict, evidence))

def sim(g, f, kind="p5_sd8_hold_steady"):
    hits = [r for r in records if r["groups"] == str(g) and r["ffn"] == str(f)
            and r["case"] == kind and r["pi"] == "fast" and not r["experts"]]
    assert len(hits) == 1, (g, f, kind)
    return hits[0]

def value(r, field):
    return float(r[field])

# Reimplement builder geometry directly from constants in the research note,
# not via codesign/event_sim/capacity.py, eng ram module or any event model.
def independent_geometry(g, f):
    nlayer=2*g
    params=8192*512+512**2+nlayer*(4*512**2+3*512*f)
    cart=16564224+(nlayer-10)*(338432+774*f+64)+10*774*(f-1344)
    highwater=(7454880+3*774*(f-1344)
       +(nlayer-10)*(2*2*128*64+2*2*2*128*4+7*24+2*512*4)
       +(max(4*g-12,0)-8)*512*4)
    return params,cart,highwater

# P-series capacity note: compare all published rows to the *unchanged* CSV.
for g, f, hold, params, tier in (
    (3, 1344, 524, 23.1, "strict"),
    (4, 1344, 680, 29.4, "strict"),
    (4, 1600, 746, 32.5, "stretch"),
    (5, 1344, 836, 35.6, "strict"),
    (5, 1600, 918, 39.5, "stretch"),
    (6, 1344, 992, 41.8, "strict"),
):
    r = sim(g, f)
    wall = value(r, "ms_token")
    iparams, icart, rdr = independent_geometry(g, f)
    assert iparams == int(r["unique_params"]) and icart == int(r["cart_bytes"])
    assert rdr == int(r["rdram_bytes"])
    params_m = iparams/1e6
    ratio = 1000 / wall
    tier_calculated = "strict" if rdr <= 7_597_480 else "stretch" if rdr <= 8_357_228 else "refused"
    claim(f"P01.{g}.{f}.wall", "capacity §1 table", f"{hold} ms", f"{wall:.6f} ms; {ratio:.6f} tok/s", "MATCH-CSV, SIM NOT RE-RUN", "SIM-TICK CSV readback")
    claim(f"P02.{g}.{f}.params", "capacity §1 table", f"{params}M", f"{params_m:.6f}M", "CONFIRMED", "ANALYTIC from independent tensor geometry")
    claim(f"P03.{g}.{f}.rdram", "capacity §1 table", tier, f"{tier_calculated} ({rdr:,} B)", "CONFIRMED" if tier == tier_calculated else "DISCREPANCY", "ANALYTIC comparison against strict/stretched ceilings")
    claim(f"P04.{g}.{f}.binding", "capacity §1, §2", "compute-bound", f"PI {value(r,'PI_busy_ms'):.3f}; CPU+RSP {value(r,'CPU_busy_ms')+value(r,'RSP_busy_ms'):.3f}; RSP alone {value(r,'RSP_busy_ms'):.3f} ms", "QUALIFY", "SIM-TICK occupancy readback; not an independent simulator reproduction")
claim("P05.g4f1792", "capacity §1", "refused > stretch", f"{independent_geometry(4,1792)[2]:,} > 8,357,228 B", "CONFIRMED", "ANALYTIC standalone builder memory formula")
claim("P06.g5-PHYS-v-SIM", "capacity §1", "835.4 vs 836.2", f"835.4 vs {value(sim(5,1344),'ms_token'):.3f}; error {value(sim(5,1344),'ms_token')-835.4:+.3f} ms", "CONFIRMED ARITHMETIC; PHYS SOURCE NOT RE-RUN", "PHYS-note value against SIM-TICK CSV")
g5=sim(5,1344)
g5_n=sim(5,1344,"p5_steady")
claim("P07.Engram-hold", "capacity §1", "836 vs none unspecified", f"hold {value(g5,'ms_token'):.3f}; no-hold {value(g5_n,'ms_token'):.3f}; delta {value(g5,'ms_token')-value(g5_n,'ms_token'):.3f} ms", "CONFIRMED CSV DIFFERENCE", "SIM-TICK distinct scenarios")
claim("P08.baseline-split", "capacity §1, §2", "CPU 358 + RSP 472; PI 713; SD 7", f"CPU {value(g5,'CPU_busy_ms'):.3f}, RSP {value(g5,'RSP_busy_ms'):.3f}, PI {value(g5,'PI_busy_ms'):.3f}, SD {value(g5,'SD_busy_ms'):.3f}", "MATCH-CSV; MISLEADING IF ADDED", "SIM-TICK overlapping resource spans")
claim("P09.1.314x", "capacity §1", "PI x1.314", "19.462/1.314 = 14.811 MB/s implicit reference", "UNVERIFIED", "Prior PHYS control must be named, raw not available in permitted scope")
claim("P10.quality-groups", "capacity §1", "-.026 / -.052 / +.002; MoE -.031; Engram -.033", "Training measurements not represented in cited CSV", "UNVERIFIED", "Need host-training run artifact; no GPU work performed")
claim("P10a.speedup-anchor", "capacity §1", "physical 1.314x PI speedup", "Independent earlier control trial needed to reproduce original ratio, source note only", "UNVERIFIED PHYS", "No new console access")
claim("P10b.frozen-heldout", "capacity §1", "simulator predicted 836.2/822.5 pre-run", f"CSV hold {value(sim(5,1344),'ms_token'):.3f}, no-hold {value(sim(5,1344,'p5_steady'),'ms_token'):.3f}; freeze history not reproduced", "MATCH-CSV; REGISTRY UNVERIFIED", "Frozen registry not edited")
claim("P10c.A2", "capacity §1 §3", "A2 router ~911.1 ->855.5, 55.6 saved", "Difference arithmetic holds; A2 fast-PI build and gate not independently run", "HYPOTHESIS / UNVERIFIED PHYS", "SIM-TICK router projection")
claim("P10d.ares-profile", "capacity §3 L4", "0.54 VU ops/cycle and 14.6% stalls", "Ares profiler raw profile not rescored; not PHYS", "UNVERIFIED EMU", "Ares finding, not measured console")
claim("P10e.F1600", "capacity §1", "FFN F1600 stretch tier", f"G4 {independent_geometry(4,1600)[2]:,} B; G5 {independent_geometry(5,1600)[2]:,} B vs 7,597,480 strict and 8,357,228 stretch", "CONFIRMED GEOMETRY, UNBUILT", "ANALYTIC")


# Real Engram INT4 34B rows, 2 and 3 gram, 4 heads, 64 values/head.
ns=(98_317,163_841)
per_row=ceil(64*4/8)+2
params_one=sum(ns)*4*64
params_twelve=params_one*12
slot_one=512*4*sum(ceil(n/4) for n in ns)
slot_twelve=512*4*sum(ceil(n*12/4) for n in ns)
packed_twelve=512*4*sum(ceil(n*12/15) for n in ns)
sd_prefix=8192*512
claim("P11.entry", "capacity §2 L1", "34 B row, 15/512 sector", f"{per_row} B/row; 15*{per_row}={15*per_row}/512 B", "CONFIRMED", "ANALYTIC")
claim("P12.Engram1x", "capacity §2", "134 MB table", f"{slot_one:,} B={slot_one/1e6:.3f} MB", "CONFIRMED", "ANALYTIC slot128, excluding SD prefix")
claim("P13.Engram12x-slot", "capacity §2", "~1.6 GB table", f"{slot_twelve:,} B={slot_twelve/1e9:.3f} GB", "CONFIRMED", "ANALYTIC slot128, excluding SD prefix")
claim("P14.Engram12x-packed", "capacity §2", "~434 MB packed", f"table {packed_twelve:,} B; +4 MiB prefix = {packed_twelve+sd_prefix:,} B={((packed_twelve+sd_prefix)/1e6):.3f} MB", "CONFIRMED WITH PREFIX EXPLICIT", "ANALYTIC")
claim("P15.lookups", "capacity §2", "8 SD reads/token", f"2 orders * 4 heads=8 sectors; {8*512:,} B/token", "CONFIRMED GEOMETRY; TIMING UNVERIFIED", "ANALYTIC, fixed lookup pattern")
claim("P16.Engram-parameter-increment", "capacity §3 L1", "+~700M", f"1x {params_one:,}, 12x {params_twelve:,}, delta {params_twelve-params_one:,} (+738M)", "QUALIFY", "ANALYTIC")
claim("P17.RDRAM-stretch", "capacity §2", "+10%", f"strict 7,597,480 *1.1 = {round(7_597_480*1.1):,} B", "CONFIRMED", "ANALYTIC")
claim("P18.RSP10pct", "capacity §3 L4", "-47 ms", f"0.10*{value(g5,'RSP_busy_ms'):.3f}={.1*value(g5,'RSP_busy_ms'):.3f} ms, exposed reduction not independently predicted", "HYPOTHESIS BOUND", "ANALYTIC 10% of SIM-TICK busy only")
claim("P19.router-fast", "capacity §3 L3", "911.1 -> 855.5, -55.6", f"{911.1-855.5:.1f} ms", "CONFIRMED SUBTRACTION, SIM UNVERIFIED", "Source router sim, unrun here")
claim("P20.W7", "capacity §3 L2", "-38.6 at 430, up to -120", "No independent W7 trace in the notes", "HYPOTHESIS / UNVERIFIED", "No new latency predicted")
claim("P21.G4-1.5", "capacity §4", "680 is 13 ms over", f"{value(sim(4,1344),'ms_token')-1000/1.5:+.3f} ms vs exact 666.667 ms/token", "CONFIRMED", "ANALYTIC")
claim("P22.G5-1.2", "capacity §4", "911 -> ~856", "911-55.6=855.4 ms; router case not same as dense", "CONFIRMED ARITHMETIC; HYPOTHESIS", "Router overlap untested")
claim("P23.G6-1.0", "capacity §4", "992 ms/1.008 tok/s", f"{value(sim(6,1344),'ms_token'):.3f} ms / {1000/value(sim(6,1344),'ms_token'):.5f} tok/s", "MATCH-CSV (EXTRAPOLATED)", "SIM-TICK not hardware, no check")
rom=64*2**20-128*2**10
g6_cart=int(sim(6,1344)["cart_bytes"])
free=rom-g6_cart
claim("P24.G6-ROM", "capacity §4", "19.3 MB; ~45 MB left", f"{g6_cart/1e6:.3f} MB = {g6_cart/2**20:.3f} MiB; {free/1e6:.3f} MB = {free/2**20:.3f} MiB free", "DISCREPANCY: MB vs MiB", "ANALYTIC from 64 MiB minus 128 KiB save reserve")
d=512;L=12;vocab=8192;fs=704;fe=640;E=7
dense=vocab*d+d*d+L*(4*d*d+3*d*1344)
shared=dense-L*3*d*(1344-fs)
experts=L*E*3*d*fe
router=L*E*d
allparam=shared+experts+router+params_twelve
claim("P25.G6-MoE-params", "capacity §4", "~42M trunk +~90M experts +~805M => .94B", f"shared trunk {shared:,}; expert {experts:,}; router {router:,}; Engram {params_twelve:,}; total {allparam:,}=0.918B", "DISCREPANCY: DENSE TRUNK DOUBLE-COUNT", "ANALYTIC replaces dense F1344 with shared F704")
claim("P26.G6-E7-fit", "capacity §4", "E~7 Fe640 fit cart", f"analytical bare record model shared {L*(338432+774*fs):,} B, experts {L*E*774*fe:,} B, plus 2,761,920 B prefix; ignores asset gaps", "HYPOTHESIS / BUILD-UNVERIFIED", "No G6 MoE ROM proof")
claim("P27.perpack-cost", "capacity §1 + 2026-10-24 update", "omitted in 836.201 SIM", "+36.689 ms/token PHYS paired ABBA G5; PHYS control ~839.309, checked ~875.998", "DISCREPANCY: OMISSION; UPDATE NOTE", "PHYS console integration note; no portable correction")
claim("P28.RSP-DMA", "capacity §2 + 2026-10-24 update", "unpriced in old split", "blocking 68.5-68.7 clk/tile, async saves 22.5, residual ~59; cannot sum as improvements", "QUALIFY; OPEN", "PHYS probe notes; SIM not refit")

# Headroom document: physical values are cited, their algebra independently checked.
ideal=2/(6*16e-9)/1e6
measured=19.462
bad=23.003
claim("H01.fast-PI", "headroom title & §Table", "19.46 MB/s", f"{measured} MB/s = {measured/(2**20/1e6):.3f} MiB/s", "CONFIRMED CONVERSION; PHYS REPORTED", "PHYS source note")
claim("H02.PGS", "headroom §Table", "PGS 11-15 19.458-19.462; PGS 10..4 19.437,19.390,19.325,19.166,18.954,18.487,17.646", "Reported monotonic values; capture not re-read", "UNVERIFIED PHYS; CONSISTENT ORDER", "PHYS note values only")
claim("H03.LAT", "headroom §Table", "LAT 5,4,3 all 19.462", "Reported equal; no independent raw Count samples", "UNVERIFIED PHYS", "PHYS note values only")
claim("H04.5cycle-error", "headroom §Table", "1387 errors/32 MiB; 1.7e-4 per 32-bit word", f"{1387/(32*2**20/4):.7f} per 32-bit word", "CONFIRMED FRACTION; PHYS REPORTED", "ANALYTIC denominator")
claim("H05.strobe-roof", "headroom §Table", "6*16ns/16-bit word -> 20.83 MB/s", f"{ideal:.6f} MB/s (decimal)", "CONFIRMED", "ANALYTIC")
claim("H06.strobe-util", "headroom §Table", "19.46 is 93.4% ideal", f"{100*measured/ideal:.3f}% / loss {100*(1-measured/ideal):.3f}% of ideal", "CONFIRMED", "ANALYTIC")
claim("H07.overhead-ticks", "headroom §Table", "631196-589824 Count ticks/256KiB ->13.8us/4KiB", f"{(631196-589824)/64/46875000*1e6:.4f} us/4KiB", "CONFIRMED", "ANALYTIC Count 46.875MHz")
claim("H08.control-ticks", "headroom §Table", "828951 vs 786432", f"delta {(828951-786432):,} Count ticks; {(828951-786432)/64/46875000*1e6:.4f} us/4KiB", "DISCREPANCY: CONTROL NOT 13.8us", "ANALYTIC, 256KiB grouping assumed")
claim("H09.real-speedup", "headroom §Reading", "5 vs 6 cycle (+20%, 23.0 MB/s)", f"(23.003/19.462-1)*100={100*(bad/measured-1):.3f}% actual; ideal strobe-only +20%", "DISCREPANCY: 20% ONLY IDEAL", "ANALYTIC")
claim("H10.ideal-recovery", "headroom §Reading", "remaining +7%", f"({ideal:.3f}/{measured:.3f}-1)*100={100*(ideal/measured-1):.3f}% throughput potential", "CONFIRMED CONDITIONAL UPPER BOUND", "ANALYTIC")
rls=[(4,0,80800920),(4,1,93965131),(4,2,106080148),(4,3,118951310),(5,0,93964779),(5,1,106080141),(5,2,118955466),(5,3,131199256)]
for pwd,rel,ticks in rls:
    speed=32*2**20/(ticks/46875000)/1e6
    claim(f"H11.RLS.pwd{pwd}.rls{rel}", "headroom §RLS", f"{ticks:,} ticks", f"{speed:.6f} MB/s (32 MiB / Count sec)", "CONFIRMED COUNT ARITHMETIC; PHYS SOURCE REPORTED", "ANALYTIC ticks-to-seconds")
claim("H12.RLS-interchange", "headroom §RLS", "all equivalent PWD+RLS pairs within .001%", f"PWD4/RLS1 vs PWD5/RLS0 {100*abs(93965131-93964779)/((93965131+93964779)/2):.6f}%; PWD4/RLS2 vs PWD5/RLS1 {100*abs(106080148-106080141)/106080148:.6f}%; PWD4/RLS3 vs PWD5/RLS2 {100*abs(118951310-118955466)/((118951310+118955466)/2):.6f}%", "DISCREPANCY: THIRD PAIR OUTSIDE BOUND", "ANALYTIC")
one_cycle=(32*2**20/2)*(.75)
increments=[93965131-80800920,106080148-93965131,118951310-106080148,106080141-93964779,118955466-106080141,131199256-118955466]
deltas=[100*(n/one_cycle-1) for n in increments]
claim("H12b.RLS-one-cycle", "headroom §RLS", "every RLS increment exactly one cycle/word", f"ideal extra {one_cycle:,.0f} ticks; observed deviations min {min(deltas):+.2f}% max {max(deltas):+.2f}%", "DISCREPANCY: ONLY APPROXIMATE", "ANALYTIC 16-bit words * CP0/PI clock ratio")
claim("H13.FIFO-depth", "headroom §Addendum", "4 x 16-bit FIFO words", "Pinned RTL source locators recorded, not physically probed", "SOURCE-DERIVED ONLY", "SC64 branch notes; snapshot not recompared")
claim("H14.gateware", "headroom §Table", "2 FF stages, 100MHz ~30-40ns valid delay", "Plausible RTL cycle budget, no capture of cart data-valid phase", "SOURCE-DERIVED / UNVERIFIED PHYS", "SC64 pinned snapshot, no FPGA changes")
claim("H15.refresh", "headroom §Addendum", "<=60ns/7812.5ns=0.77%", f"{100*60/7812.5:.4f}%", "CONFIRMED CONDITIONAL MODEL", "ANALYTIC worst-case bound")
claim("H16.row-change", "headroom §Addendum", "<=60ns/98us=0.06%", f"{100*60/(2048/20.8333333333e6*1e9):.4f}% at ideal 20.83 MB/s", "CONFIRMED CONDITIONAL MODEL", "ANALYTIC")
claim("H17.residual", "headroom §Addendum", "<=0.83%, residual ~5.8%", f"({100*(1-measured/ideal):.3f} - {100*60/7812.5 + 100*60/(2048/20.8333333333e6*1e9):.3f})% of ideal", "CONFIRMED CONDITIONAL; NON-ISOLATED", "ANALYTIC, independent cause not measured")
claim("H18.PGS-LAT-DMA-scope", "headroom §Reading", "stock PI settings optimum; no other lever", "Only measured sweep settings; offsets and interference not exhausted", "QUALIFY", "PHYS scope not global optimum")
claim("H19a.lat2", "headroom §Table", "LAT 2 <=4 ticks per 64 KiB, 1-2 bad words per 32 MiB", "No raw LAT2 series in accessible cited notes", "UNVERIFIED PHYS", "Reported source count only")
claim("H19b.pwd3", "headroom §Table", "PWD3 RLS1 500 bad words; 10-22 other errors", "No raw bit-error rows read", "UNVERIFIED PHYS", "Reported source count only")
claim("H19c.dom1-set", "headroom §Addendum", "11 RLS set-R configs and 29 expected set-S", "Eight PWD4/5 cells visible in this table; three other configs not tabulated", "INCOMPLETE TABLE / UNVERIFIED RAW", "Repo note not raw capture")
claim("H19d.FIFO-rate", "headroom §Addendum", "FIFO 4 x 16b, SDRAM 100 MHz, 2 KiB row", "Source-derived controller parameters, not a valid end-to-end latency extrapolation", "SOURCE-DERIVED ONLY", "Hardware source not reread")
claim("H19.soak", "headroom §Reading", "1.9 GiB and zero errors", "Cited external physical session not re-read", "UNVERIFIED PHYS", "No private assets opened")

print("# Independent fast-PI capacity and headroom arithmetic audit (2026-10-25)")
print()
print("**Scope:** stdlib arithmetic from public repo constants and the immutable candidate CSV. No import or execution of the event simulator, no new GPU/console work, no private capture reads. Decimal MB = 10^6 B; MiB = 2^20 B. Evidence labels: ANALYTIC, SIM-TICK, PHYS, SOURCE-DERIVED, HYPOTHESIS. Physical timing reported from cited repo notes, never recreated.")
print()
print("## Verdict table: all numbered capacity/headroom assertions")
print()
print("| ID | Source | Original value | Independent result / limit | Verdict | Evidence |")
print("|---|---|---|---|---|---|")
for ident,source,stated,recomputed,verdict,evidence in checks:
    cells=(ident,source,stated,recomputed,verdict,evidence)
    print("|"+"|".join(str(x).replace("|","/").replace("\n"," ") for x in cells)+"|")
print()
print(f"**Claims tracked:** {len(checks)}; **discrepancy/omission:** {sum('DISCREPANCY' in c[4] for c in checks)}; **confirmed or algebra-checked:** {sum(c[4].startswith('CONFIRMED') for c in checks)}; others explicitly bounded, extrapolated, source-reported or unverified.")
print()
print("## Architecture decision")
print()
print("- **G5/fast PI model:** frozen candidate CSV SIM-TICK hold = 836.201 ms/token, without SD hold = 822.460; their 13.741 ms difference is a scenario difference, not the 6.740 ms busy SD time. The PHYS pair after check: baseline mean 839.309 ms, integrity-check mean 875.998 ms, difference +36.689 ms/token. Do NOT add PHYS +36.689 to other SIM rows as if it were a measured candidate result.")
print("- **Critical path:** SIM-TICK G5 resource occupancy PI 712.805 ms, CPU 358.298, RSP 471.587. CPU+RSP = 829.885 ms, greater than PI 712.805; PI overlaps compute. The CSV's single-resource `binding_resource=RSP` is not a proof that isolated RSP busy exceeds PI; it does not.")
print(f"- **Engram:** 1x {params_one:,} params, 12x {params_twelve:,}, gain {params_twelve-params_one:,}. 12x packed image {packed_twelve+sd_prefix:,} B (includes 4 MiB SD prefix), 12x slot128 table {slot_twelve:,} B without prefix; packed layout unproven on console.")
print(f"- **G6 E7:** trunk after shared-FFN replacement {shared:,}, experts {experts:,}, router {router:,}, 12x Engram {params_twelve:,}, all {allparam:,} params. 0.918B, not a direct sum of dense 42M and extra experts. No G6 MoE build or quality validation.")
print("- **PI headroom:** 19.462 MB/s is decimal; 20.833 MB/s is an ideal 6-cycle/16-bit-word strobe-only ceiling, not a realizable prediction; observed invalid 5-cycle 23.003 MB/s is +18.2%, not +20%, relative to valid baseline.")
print("- **DMA / RSP:** source notes 2026-10-24_rsp_dma_hide_arms_physical_v1.md and 2026-10-24_rsp_residual_account_and_probe_design_v1.md give PHYS 22.5 clk/tile savings from asynchronous activation, PHYS 68.5 clk/tile if the activation DMA is eliminated, and ~59 clk/tile residual unexplained at the production stage. Alternative arms are NOT additive. Predict nothing new in ms/token from these numbers.")
print()
print("## Traceability and limits")
print()
print("- capacity §1-4: `docs/research_notes/2026-10-22_capacity_plan_v2_fast_pi.md`; static candidate rows: `docs/research_notes/2026-10-22_capacity_pareto_v4_dense_predict_6292411e.csv`; density and layout code examined but NOT invoked in this audit: `codesign/event_sim/capacity.py`, `codesign/event_sim/engram_capacity.py`.")
print("- headroom §Table/§Reading/§Addendum: `docs/research_notes/2026-10-24_fast_pi_headroom_v1.md`. PHYS provenance is as recorded there, including the capture paths, not new verified raw counts.")
print("- integrity PHYS: `docs/research_notes/2026-10-24_fast_pi_per_pack_check_integration_console_v1.md` §Console results; `docs/research_notes/2026-10-24_rsp_lane_sum_kernel_physical_v1.md` §Answer.")
print("- Unknown: overlap under alternative geometries, G6 kernel tile/check scaling, packed15 CPU unpack cost, exact G6 MoE ROM USB gap/placement, RDRAM contention, RSP 59-clk residual, 12x Engram actual quality. Source-derived RTL timing does not prove faster correct stock gateware.")

print()
print("## RESULT")
print()
print("- Built stdlib-only independent recomputation, 12 local unit tests, and this 84-claim audit without opening private captures. Stated PHYS values remain source-reported unless a public repo artifact was independently checked.")
print("- Test order: red stage A 6 failed/2 passed, red stage B 3 failed/9 passed; after note/test correction 12 passed. No event-simulator or physical-run timing was generated.")
print("- Recommendation: use the 1x G5 physically checked integration as the timing anchor; keep unchecked dense/MoE G4/G6 and 12x Engram as architecture *hypotheses*, not 1.0-1.5 tok/s hardware commitments. Resolve the check scale and 59 clk/tile stage residual before finalizing.")
print("- Still UNKNOWN: G4/G6 checked full-path throughput, G6 MoE placement/quality, packed15 extraction cost, per-stage contention and stock-gateware root cause.")
print("STATUS: DONE")
