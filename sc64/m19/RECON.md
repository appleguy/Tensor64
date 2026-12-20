# m19 N1 plan → SC64 skeleton-executor input mapping — RECON

Work: `lane/opencode/t64.sc64-m19-recon` · Read-only recon, nothing modified.

## 1. m19 plan artifacts (per-node schedule, formats, paths)

Canonical plan of record (headline 509.135 ms; token map `n1p-32x3m19`, N1-DESIGN v0.16 table):
`/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214/unified-planner-20261217/display320-20261218/run-m19/out/k32x3keep0-r51.5-console19-m32.addr.json`

Same dir: the other four cases — `k32x3keep0-r51.5-measured19-m32.addr.json`, `...r47.5-console19-m32.addr.json`, `...r47.5-measured19-m32.addr.json`, `...r47.5-measured19-w8head-m32.addr.json` (+ `.json` variants without addr).

Format (verified by parsing console19):
- `problem`: `blocks` (660: 180 weight + 480 per-visit expert; bytes = raw + 8, e.g. expert `A1.x0a` raw 41,280 / bytes 41,288 / pi 830; weight raw ∈ {33,024, 37,152, 66,048, 99,072}), `ops` (606: CPU 21 incl. per-layer `select` (dur 398) and one SD `ngram.sd` dur 6,525; RSP 584), `cap` 6,024,416, `issue` 5, `lead_in` 8, `last` 'sample', `static` sum 2,396,960, `name`.
- `plan`: `addr` (693 entries; **span start x = dst − lead_in**, per `unified-planner-20261217/check.py:99-102`: `dst = x + lead`, span = [x, x+lead+raw)), `cart` (**1,460 keys**, offsets image-relative base 0, max 60,888,008 → total ≈ 60.93 MB: 180 weights at 8, 33,032, 66,056, … then the 1,280-slot expert pool `A.expert0`…`E.expert255`, stride 41,280, layer starts 8,090,888 / 18,658,568 / 29,226,248 / 39,793,928 / 50,361,608), `loads` (576 `[block, j, time]`, j 0..4), `start`, `late` (25). No `cart_mode` (2 KiB align2k rule not enforced).
- `result`: ms 509.135, peak 5,990,776, free 33,640 (arena top 6,020,632 B, N1-DESIGN v0.17).
- `cart` is exactly `cartpad.layout(z)` (`unified-planner-20261217/cartpad.py`: weights first at raw stride, 8 B pad before any 128 KiB-page-start item, then 256 experts/layer). Verified: 0 cart entries at page starts, 0 within (0,8). Per-visit ids `A1.x0a…` are NOT in `cart` (0 of 480) — the ROM holds the pool; loads name per-visit blocks.

Related: `unified-planner-20261217/rsp-mem-20261219/{RESULT.md,imem_out.json}` (IMEM 3-page overlay OPTIMAL, 4,068/3,458/3,556 B, **66 swaps/token × 13.2 µs = 0.871 ms**, vs plan's 122-swap charge; 2 pages infeasible); `unified-planner-20261217/sd-fidelity-20261219/task.md` (lane `t64.planner-sd-fidelity`, OPEN — no RESULT.md yet); `display320-20261218/RESULT.md` (five-case replay PASS evidence); `core63/N1-DESIGN.md` v0.13/v0.15/v0.16/v0.17 (L313, L348–349, L357–389).

## 2. Pipeline + diff to feed m19

Pipeline (all argv[1]-overridable; defaults hardcoded to old measured-m32):
`addr.json` → `opus-peer-20261218/dag.py` → `sched-<name>.json` (+ overwrites `dag-out.json`) → `gen_skeleton.py` → `skeleton_<name>.h/.json` → `sc64/ladder/skel/gen.py` → `plan.h`.

`dag.py` needs **no code change** for m19: it consumes `plan['addr']`/`blocks` generically (`dag.py:26,70-74`), strict replay already PASS on all five m19 cases (`require_addr=True`). Expected output: 1,183 nodes (606 ops + 576 loads + END), `issue_us` 5. Note `dag.py:190-192` writes beside itself, overwriting the existing old `dag-out.json` — run from a copy or accept it.

Required diffs (gen_skeleton.py / gen.py), for the 8 B padding + no-head-on-page-start plan:

1. **NADDR/NBYTES convention (key finding).** Old plan has no lead: sched `addr` = payload dest, `bytes` = raw. m19 sched `addr` = span start x (= dst − 8), `bytes` = raw + 8. `skel.c:123,130,152-154` expects payload dest + raw payload size (`seg_dst = NADDR[i]`, `seg_left = NBYTES[i]`, DMA writes at `arena+seg_dst`, pattern check over `nb` bytes from `arena+NADDR`). Feeding raw values would DMA at dst−16 and check lead words. **Fix in gen.py:16 (or dag.py emit): for load nodes `NADDR = addr + lead_in`, `NBYTES = bytes − lead_in`** (`lead_in` readable from the sched JSON's `plan` key / addr.json `problem.lead_in`). With this: LEAD DMA writes [dst−8, dst+raw) = the planner's span; payload lands at dst; pattern check compares `p[k] == pat(o + 4k)` over raw bytes — passes because `mkrom.py` fills word at cart byte offset X with `pat(X)` (same formula as `skel.c:87`); page-start fallback (no lead) still writes raw at dst and checks clean. `ARENA_BYTES` (gen.py:11-13, from max(addr+bytes)) is span-end based → unchanged/correct.
2. **ROM base.** Old header rows carry absolute cart offsets ≥ 0x200000 (`SK_ROM_BASE 0x200000u`, `gen_skeleton.py:72` `ROM0 = 2<<20`); `skel.c:130` computes `seg_cart = NORMAL + HROM[i] − 0x200000u + shift_b`. m19 `plan['cart']` is image-relative from 8. **gen_skeleton must emit `rom = 0x200000 + plan['cart'][block]`** (keep skel.c's −0x200000) — or drop the −0x200000 in skel.c. `SK_ROM_END` must become 0x200000 + ~60.93 MB ≈ 0x3E29000; `mkrom.py` hardcodes old end `0x1c9cd00+0x20000` and must be regenerated for the ~63 MB image.
3. **ROM layout source.** `gen_skeleton.py:71-75` builds its own first-use-per-block layout from `z['blocks']` (includes the 480 per-visit experts at bytes stride, no page-start pad, ignores `plan['cart']`). Must be replaced by `plan['cart']` + the pool mapping (below). Skeleton timing is layout-insensitive within the pool (all slots 41,280 B), so a deterministic provisional mapping suffices for timing-only replay; true routing needs ML.
4. **Hardcoded defaults.** `dag.py:124`, `gen_skeleton.py:12`, `gen.py:4,22,34,37` (old `k32x3keep0-r51.5-measured-m32` paths) — pass argv or repoint.
5. `gen.py:27` asserts (`r[6]==dur_us`, `r[5]==planned_us`) and the 12-field row regex (L23) still match gen_skeleton output; `plan.h` gets NN≈1183, NPRED, `ISSUE_US` 5, `ARENA_BYTES` from m19 (≤ cap 6,024,416; v0.17 arena top 6,020,632 — fits 8 MiB RDRAM).

## 3. skel.c changes (line refs) — `/Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214/sc64/ladder/skel/skel.c`

- **L70-73, L84, L97-99, L100-117 — IMEM overlay.** Today: 4 ucode slots (UC_GEMV/UC_PAIR/UC_SPIN, `rsp_l1w4r.code`/`n64bin`/ucode@0xF00), selection L102 `NK==2 ? UC_PAIR : (HK==3 ? UC_SPIN : UC_GEMV)`, swap accounting `swap_t/swap_n[4]`. m19: 3-page overlay (p0 elem,wide_add,pair / p1 gemv,norm,rope,elem,swiglu,wide_add,softmax / p2 rope,elem,attn,softmax), 66 swaps/token = 0.871 ms. **Needs a per-step page tag that no artifact provides** (ask ML; `imem_out.json` gives kernel-name lists only; op-id suffixes don't map 1:1). Add a column/array (e.g. `NPAGE[NN]` or a `sk_step_t` field) emitted by gen_skeleton + gen.py.
- **L119-127 `seg_issue` + L143-148 — LEAD/HEADFIX.** LEAD path (early 8 B start at `arena+seg_dst−8`, save/restore `lead_sv`) is console-validated (M5/M6, `sc64/ladder/skel/RESULT.md`). Page-start segments must NOT lead: guard L123 `(seg_cart & 0x1FFFFu) >= 8` already falls back. Old HEADFIX re-reads 3×8 B at LAT 5/PWD 3 after **every** segment (L48-55, L146-148; 5.1 ms/token) → replace with M6's single 8 B repair at **LAT 12/PWD 1, REP_N 1** (0.54 ms/token) only when `!lead_on` (HEADFIX 0). m19 base cart has 0 page-start heads; only split segments / shift_b-induced page starts hit repair. Planner already charges 13.562 µs/page-start + 4 µs continuation in `pi` (`problem.py` M18 table; v0.15 L348–349) — no double charge needed if skel.c matches M6.
- **L130 `start_load`** — `seg_cart = NORMAL + HROM[i] − 0x200000u + shift_b`: HROM must be absolute (see §2.2); ALIGN block (0x7E8) unused for m19 (planner guarantees 8-aligned, no align2k).
- **L152-154 pattern check** — over `NBYTES` from `arena+NADDR` with `o = ld_o` (cart offset incl. shift_b): requires §2.1 conversion + mkrom.py pat coverage to the new ROM end.
- **L165-169 `sd_token`** — today 8 random 512 B reads over 512 MB + `sc64_cmd('C',1,0,0,0)` + `arm(2)`. m19 `ngram.sd` 6,525 µs = 8×856 + 180 re-arm modeled; **real n-gram pattern pending `t64.planner-sd-fidelity`** (could grow to ~14 ms/token, v0.8b). Re-arm sequence matches N1-DESIGN v0.8a (SD start-up config id 1 = 4, PWD 0 bad reads until cleared).
- **L170-176 `run_cpu`** — NK==4 waits pi_busy then `sd_token`: consistent with dag `kind_of` SD→sd; K map (gen.py:5 `cpu:0,rsp:1,pair:2,load:3,sd:4,end:5`) and chain split L203 (1/2→rl, 3→ll, 0/4→cl) unchanged.
- **L209 `shift_b = tk*4104 & 0xFFF8`** — M3 origin (16 × 128 KiB blocks cycle); m19 cart ~60.9 MB — verify stride/cycle; shift_b can move a block into a page start → lead guard false → repair path (payload still at dst; check `o` includes shift_b, still passes).
- **L232** hardcoded `plan_ms=502.328` → 509.135 (console19) or 514.137 (measured19) — canonical case = ask ML.
- **L184 display** already 320x240 16bpp — matches m19 decision A, no change. L205-231 token loop, L228-230 N dumps, `ana.py` analyzer all reusable.

## 4. Missing — must ask ML (tensor64-ml / planner lanes)

1. **Per-step IMEM page tags**: op-id → kernel-name → page map for every RSP step (incl. how pair/spin sit among pages); `imem_out.json` has no per-step tags. Blocks the 3-page overlay executor.
2. **Real n-gram SD read pattern** per token: lane `t64.planner-sd-fidelity` (task.md only, no RESULT.md); needed to replace `sd_token`'s random 512 B reads and re-validate 6,525 µs.
3. **Expert routing map**: per-visit expert load (`A1.x0a`…, data-dependent via CPU `A1.select` dur 398) → pool slot `L.expertN` (stride 41,280). No artifact. Confirm a deterministic provisional mapping is acceptable for timing-only replay (it is layout-insensitive).
4. **Canonical skeleton case**: console19 r51.5 (509.135 ms) assumed; confirm + confirm `issue_us` 5, cap 6,024,416.
5. **~63 MB cart image** (0x200000 + 60,929,288 B) fits SC64 flash/mkrom pipeline (old ~30 MB)? Confirm HROM absolute-base convention.
6. Minor: `plan.late`/flex semantics (likely ignorable for skeleton); whether `pi`'s repair charge covers internal 128 KiB split segments (verified: `problem.py` adds `repair*ps(off,raw)` per block — yes for base layout).

---
Author: t64-sc64-m19-recon (OpenCode session ses_d70530583ffedvoWJFW5eTtlJY), work `lane/opencode/t64.sc64-m19-recon`. Read-only; no files modified.

DONE lane/opencode/t64.sc64-m19-recon completed | 3 lines | /Volumes/sNVM/workspaces/Tensor64/codesign/l1-20261211/cycle-12b-20261212/integrated-20261214/sc64/m19/RECON.md