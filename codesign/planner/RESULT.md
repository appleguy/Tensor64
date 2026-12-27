# Planner for one whole N1 token: result (Thu 12-24)

**With perfect knowledge of the next experts, today's order of work could run a token in 433 ms instead of 456, and no schedule of that order can beat 428 ms.** The console cannot know the experts that far ahead, and my first plan without that knowledge does not beat the current build. So a better schedule alone has at most 5 to 6% to give. Larger gains need less CPU and vector-chip work.

## Headline numbers

| | ms per token | Kind of number |
|---|---:|---|
| Current build | 456.3 | measured on the console |
| Same, forecast by tensor64-speed's replay | 455.9 | simulated; this token was used for calibration |
| Planned schedule, five real tokens from five prompts | 433.2 to 434.2 | simulated, routes known in advance |
| Lower bound for those tokens | 428.2 to 428.5 | proven inside the model, not for the hardware |
| Gap between plan and bound | 1.1 to 1.3% | |
| Same plan (prompt 0) scheduled by Tick | 433.7 | simulated, second scheduler, same costs |
| Plan without knowledge of the future, 3 of 32 forecasts wrong | 483 to 484 | simulated; overcharges wrong reads |
| Same, perfect forecast of the next visit only | 456 to 457 | simulated |

The build traced here is the one before main `e7dde3ccb` (read half of the forecast experts ahead: -3.5 ms in the emulator).

## Best three findings

1. **CPU and vector-chip work is what to cut.** An instant card would save only 64 ms of 456. The other 392 ms is CPU work (about 200 ms) and waiting for the vector chip (about 190 ms). In the planned schedule the card sets the pace for 93 ms, only at the start and end of the token, where the big dense matrices load. CPU and vector chip set it for the other 340 ms.
2. **Knowing which experts to keep is worth more than knowing them early.** Learning a visit's experts after 3 of the previous visit's 16 pairs, instead of far in advance, raises the bound by only 0.9 ms. Choosing what to keep without seeing the future costs the whole 23 ms gain in my policy.
3. **The vector chip idles 93 ms a token even with an instant card,** 69 ms of it inside the 15 expert visits (4.6 ms each). Nearly all those gaps wait for a CPU result, so reordering cannot fill them.

**A difference from tensor64-ml's critical path.** The totals agree. But in today's order the card chain (456 ms) is just longer than the CPU and vector-chip chain (392 ms), and the path traced through the dependencies has 329 ms of card time. So a 10% faster card would save 21 ms today, and a 10% faster CPU only 3.7. Card gains stop at 64 ms in total.

## What to change, ranked by the CPU and vector-chip path

All simulated. "Today" is the saving with nothing else changed; "path" is the saving once the card is no longer in the way.

| Change | Today | Path |
|---|---:|---:|
| 1. Norms, gates and packing at half the CPU time (108 ms now) | 8.7 | 25.8 |
| 2. Attention softmax at half the CPU time (40 ms now) | 6.3 | 19.2 |
| 3. Work right after the experts at half the CPU time (16 ms now) | 3.3 | 8.2 |
| **All three together** | **17.2** | **53.1** |
| Expert pair kernel 10% faster | 5.4 | 16.2 |
| 4-bit row kernel 10% faster | 2.0 | 7.1 |

"Half" is a size for comparison, not a promise. Nobody has built these. Recipes, all in `repo/sc64/n1/n1.h`:

1. **Norms and packing.** `n1_norm` writes 512 scaled floats, then `n1_w4_prep` reads them back to pack them. Where the floats are not used again (`n1_dead` marks them), scale and pack in one pass and never store them. The peak is needed before packing: have `n1_w4_add` return it with the sum of squares. Rounding of the peak may change, so compare outputs.
2. **Softmax** (`n1_attn`, line 580). It makes four passes over the window per head: scale and maximum, exponent, total and new maximum, rounding. Try the exponent and weights on the vector chip, for two heads per launch. The sums are already launched per head pair, so order alone gains nothing here.
3. **After the experts** (`n1_core`, line 727, then the next visit's first line). Four passes run one after another while the vector chip idles: `n1_experts_get`, `n1_rms`, its `n1_norm`, `n1_routeq`. Add up the squares inside `n1_experts_get`, in the same order, so the result should stay bit-identical. Make the 8-bit route input in the same pass as the norm. Then start `n1_w8_go`.

A cheap extra on the card side: write each dense matrix so that it loads in transfers of up to one 128 KiB page. It saves 3.3 ms in today's order.

## Check against console timings kept out of calibration

Predictions were frozen at 12:52 AM (sha256 `1ae3d9b0…1364`) before I read any held-out row, and not adjusted since.

| Held-out timing (tensor64-sc64, image C) | Cells | Median error | Worst |
|---|---:|---:|---:|
| Card transfer, 11 other sizes, fast timing | 11 | 0.7% | +8.5% (24 bytes) |
| Card transfer, two slower timings | 22 | 0.1% | +4.8% |
| SD, 2 and 8 sectors, stock firmware reads | 2 | 0.5% | -0.6% |
| SD, queue of 32 | 1 | 0.2% | +0.2% |
| **SD queued reads, two alone and three beside a card stream** | 5 | **42.9%** | **-72%** |
| Memory shared by three or four users, picture off | 47 | 2.4% | +124% |
| Same, picture on | 47 | 4.9% | +124% |

- **SD beside a card stream: my frozen prediction was wrong beside 64 KiB transfers.** I assumed no effect; the console showed 1,292 µs for every size (-72% at worst, the row above). Alone, the two sizes were within 3.5%.
  - Correction from tensor64-sc64, 12-24: 1,292 µs is not card latency. The CPU sees a finished read only when the running card transfer ends, and that was a 64 KiB one. With 4 KiB transfers the unloaded line holds, plus up to about 85 µs. The rule is now `model.sd_seen_us()`.
  - sc64's current table uses 4 KiB transfers, so `model.py` now prints 3.5% median, -6.3% worst for this row. The 42.9% above is the score against the first table (their run-5) and stays as the record.
- **The graphics chip's share is wrong** by up to a factor of two when others use memory. It does no work in this decoder, so the schedule is unaffected, but do not use `shares()` to plan graphics.
- **No whole-token time was held out.** The 455.9 against 456.3 agreement is on calibration data.

## The `e7dde3ccb` prediction missed (added 1:15 AM by tensor64-speed)

| ms | Predicted, frozen (`data/prediction-e7dde3ccb.json`) | Console (tensor64-sc64) |
|---|---:|---:|
| Position 55 | 455.8 (-0.5; -3.8 to +2.7) | **450.1 (-6.1), outside the range** |
| Mean of positions 6 to 63, change | -2.4 | -4.6 |

- **Neither suspected fix explains it.** The prediction already used 82 slots, and `ahead.py` takes only the compute steps
  from speed's trace, which the fix to that trace's first pending load does not change (checked: identical).
- **What differs:** the console's gain is one shorter wait, for the head's matrix (position 55: `w8` 21.5 to 15.5 ms and
  `pi` 40.8 to 34.9, the same wait in two columns), and it read 0.1 MB **less** (20.70 MB against 20.78 to 20.82), where
  the model read 0.32 MB more. So `ahead.py`'s slot policy or its drawn forecast is wrong about re-reads; which is not
  established. The console had 70 slots at boot (84 at position 55), too near 82 to matter.
- **Spread:** one AHEAD=32 run of three read 452.0 instead of 456.3 (mean 443.98 instead of 448.2), unexplained. Do not
  trust a single-run difference under about 4 ms.
- **Slots in the headline:** the figures above are at 68 slots, a full window. At position 55 (82 slots) the same code
  gives a bound of 416.2 ms and a flow plan of 420.7, memory not placed (tensor64-speed's review).

## Many table reads per token from the SD card

tensor64-engram and tensor64-speed priced this tonight and I did not redo it: about 500 sectors a token for +10 ms if the values are used after visit 6 and copied in long blocks, +54 ms if copied sector by sector as now (replay estimates). `sdread.py` adds the layout rule from the new console timings:

- One more neighbouring sector costs 25 µs, a new command 367 µs. For card time alone, reading through gaps of up to 14 sectors pays; their figure is 7.
- 512 random sectors need about 177 ms of card time; in records of 4 sectors, about 56 ms (estimates). So make records of 4 sectors, queue at the token's start and use the values late.
- Keep card transfers short while SD results are due, because a result is seen only when the running transfer ends (up to 1.3 ms behind 64 KiB, about 85 µs behind 4 KiB).

## Unproven

- Nothing here has run on the console as a schedule.
- The 433 ms needs the routes in advance, and each plan repeats one token for ever. Real text changes experts every token. The bound over four consecutive real tokens is similar (428.4).
- The bound holds for today's order of CPU and vector-chip work, kernel times and 68 expert slots.
- Memory contention is inside the measured times, not simulated again when the overlap changes. The time card interrupts take from CPU work is assumed to be zero.
- SD, graphics and display are tasks in `system.py` since 4:50 AM (last section), but `flow.py` and `bound.py` do not plan them: no best schedule or lower bound includes them.

## Build next

1. Recipe 3 first: smallest, and probably bit-identical. Then recipe 1. Measure both on the console.
2. A better rule for which experts to keep, learned from routes and tested on other prompts. The most it can give is the 23 ms.
3. Hold out whole-token times for a build this planner has never seen.

Schedules for the page: `plans/prompt*-position*.json` (format in SCHEDULE.md). How it works and how to run it: README.md.

Author: health's planner helper (Claude Opus 5.6), session 73b0367c-9f40-5137-a499-970d43482709

## With the decoder's own forecast, and one blind prediction (added 4:30 AM PST 12-24 by tensor64-speed, Claude Sonnet 5.6)

`measured.py` replaces the drawn forecast by the one the decoder computes, and the old routes by the experts of the text the
card build writes (they agree for the 15 prompt positions, then write different words). Simulated; 84 slots at position 55.

| AHEAD 32 to 16 | Console (tensor64-sc64) | Model now | Model, frozen before |
|---|---|---|---:|
| Position 55, ms | 456.3 to 450.1 (-6.1) | 453.0 to 450.0 (-3.0) | -0.5 |
| Mean of positions 6 to 63, ms | 448.2 to 443.6 (-4.6) | 449.0 to 444.8 (-4.2) | -2.4 |
| Read at position 55, MB | 20.78-20.82 to 20.70 | 20.86 to 21.28 | +0.32 |

- The wait for the dense matrices at position 55 now falls 6.2 ms in the model (38.0 to 31.8); the console's wait for the
  head's matrix fell 6.0 (21.5 to 15.5).
- **Solved at 4:50 AM (last section): this was the wrong text, and the read volume now matches.** As first written: the model waits 3.1 ms more for experts and reads 0.4 MB more; the console read 0.1 MB less. The slot
  policy in `ahead.py` matches `ex_plan` and `n1_prefetch` line by line. Cause not found.
- No video cost is added: the calibration run showed a picture (see `measured.py`).

**Blind prediction** (`data/prediction-ahead-8.json`; the console's answer is in the last section): `AHEAD 8` instead of 16 costs
**+12.5 ms at position 55 and +11.1 ms on the mean of positions 6 to 63**, and reads 0.76 MB more. The model overstated the
cost of re-reads last time by about 3 ms, so the measured loss may be smaller. One console run of three has read 4 ms low:
judge it on the mean.

## SD card, graphics chip and picture, and the right text (added 4:55 AM PST 12-24)

**The planner now has SD reads, live drawing and the picture as tasks in the token (`system.py`), and reads exactly as many bytes as the console.** It still puts the time of extra work too low. Everything is simulated unless marked console.

### What can now be planned

| Added to the token | Change, ms |
|---|---:|
| 8 Engram rows from the SD card (position 55) | +0.2 |
| 256 single SD sectors queued at the start and used at visit 6, copied at boot timing (mean) | +27.5 |
| The same, copied at the fast card timing (mean) | +5.4 |
| The same, but used at visit 2, boot / fast copy (position 55) | +52.7 / +30.5 |
| 640-wide picture instead of 320 (mean; from the console's cost of the first picture) | +4.4 |

"Mean" is over positions 6 to 63. The SD card works through its list alone (at most 63 waiting), and the CPU sees a finished read only when the running card transfer ends. The present picture adds nothing, because the calibration run had it on; only `display="off"` or `"32"` changes the time.

### Best three findings for kernel authors

1. **For SD tables, speed up the copy first.** Queueing a sector costs about 4 us of CPU and the card reads it in the background. Copying it into RAM at boot timing costs about 98 us with the card bus blocked. 256 sectors cost 22 ms less with the fast copy. Nobody has tried a fast copy of a sector that has just landed.
2. **Then use the values late.** Used at visit 2 instead of 6, the same 256 sectors cost about 25 ms more, because the CPU waits for the SD card.
3. **For live drawing, count CPU time, not pixels.** Blending the whole display area at every visit adds only 0.06 ms in the model. The CPU work that builds the drawing is what the model sees, and the console shows 1 to 2 ms more than that.

### The wrong text: why re-reads looked overstated

`measured.py` took its experts and forecasts from the card build, on the belief that the console times those words. It does not. The token ROM always takes the best word, the card build draws its words, and the two texts part at position 14 (word 385 against 317). I ran the token ROM itself in the emulator with tensor64-speed's forecast log: all 64 words and checksums equal the console's (`data/forecasts-token.json`).

| Model against console | Card build's text | Right text |
|---|---:|---:|
| MB read at position 55, AHEAD 32 / 16 / 8 (console 20.78 / 20.70 / 21.65) | 20.86 / 21.28 / 21.89 | **20.78 / 20.70 / 21.65** |
| MB read at positions 7, 23 and 39, three builds | not compared | all 9 equal to 0.01 |
| Time per position, correlation over 17 to 63, AHEAD 32 / 16 / 8 | 0.44 / 0.52 / 0.49 | **0.79 / 0.88 / 0.98** |

So the copy of the slot policy in `ahead.py` is right. Use `system.positions()` for the console's token ROM. `measured.py` and its data stay as they are because the frozen prediction names them.

### Blind prediction AHEAD 8: the console's answer

Measured by tensor64-sc64 at 4:39 AM, after the prediction was committed (063f3d62e). One run of each build; 64 of 64 words and checksums the same. The frozen file is unchanged.

| AHEAD 16 to 8, ms | Predicted blind | Console | Model on the right text, afterwards |
|---|---:|---:|---:|
| Mean of positions 6 to 63 | +11.1 | **+13.0** | +11.6 |
| Position 55 | +12.5 | **+12.1** | +12.6 |

The size and direction were right, and the mean was 1.9 ms low. The good figure at position 55 was partly luck, since it was computed on another text. AHEAD 8 is slower: keep 16.

### Every check against figures I did not fit, with the misses

I had read these console figures before writing `system.py`, so they are not blind. `system.py --check` prints them all.

| Check | Model | Console | |
|---|---:|---:|---|
| Queue 16 / 32 SD records, us | 76 / 140 | 75 / 138 | good |
| Collect 16 / 32, us | 268 / 536 | 272 / 540 | good |
| List of 32 sectors, us | 11,740 | 11,724 | good |
| One read of 2 / 8 neighbouring sectors, us | 387 / 537 | 414 / 562 | 4 to 7% low |
| One read of 1 / 4 / 16 beside card traffic, us | 362 / 437 / 738 | 360 / 446 / 788 | up to 6% low |
| 63 records in the SD test's token, us (1 / 4 / 10 MiB) | +1,319 | +2,370 / +2,592 / +2,150 | **miss**, about 17 us a record |
| 8 records in the same test at 10 MiB, us | +178 | -294 | **miss**, wrong sign |
| The decoder's own 8 rows, ms a token | 0.2 | 0.5 | **miss** |
| Picture off, mean, ms | -2.1 to -3.0 | -4.4 | **miss**, explains half to two thirds |
| Picture off, position 55, ms | -3.3 to -4.1 | -4.2 | near, partly luck |
| AHEAD 32 to 16, mean / position 55, ms | -3.8 / -2.5 | -4.5 / -6.1 | position 55 is a **miss** |
| Expert board, three builds, mean, ms | +0.8 / +1.7 / +1.1 | +1.5 / +3.2 / +3.2 | **miss**, 0.6 to 2.1 low |
| Lanes, mean, ms | +2.0 | +1.9 | good |
| Discs, mean, ms | 0.0 | -1.0 | **miss**, unexplained |

For the drawings the model was given the console's CPU time, so only the effect on the rest of the token is tested.

### New blind prediction: `data/prediction-system.json`

Written 4:50 AM, committed as a4a68e278, no console run yet. Mean of positions 6 to 63 against the same ROM without the change:

- 256 SD sectors a token, used at visit 6, copied at boot timing: **+27.5 ms** (26.0 to 33.3).
- The same with the fast copy: **+5.4 ms** (3.9 to 11.1).
- Picture 640 wide instead of 320: **+4.4 ms** (2.9 to 6.7).

The ranges are my judgement, not statistics. The file says what would prove each one wrong.

### Wrong or unproven

- **The good absolute means hide two errors.** Attention on the CPU grows from 11 ms at position 7 to 31 ms at 55 (console); the model keeps the cost of position 55 everywhere. It is up to 8 ms slow at early positions and 2 to 7 ms fast at late ones.
- CPU and vector chip slow each other down when both use memory. That is not modelled. It may explain part of the low figures for late positions, the picture and the board. Not tested.
- The 17 us a record in the SD test may be the test's own comparison of the data. That is my reading of its code, not tested.
- The graphics chip's real time inside the decoder has not been measured.
- `what_if.py`, the plans and the bound use the recorded token at position 55, which is the right text. They are not affected.

### Build next

1. Let attention cost depend on the position. The console logs already have the figures.
2. Model CPU and vector chip sharing memory, then repeat the picture and board checks.
3. Run the fast-copy case first of the three predictions: it decides whether large SD tables are affordable.

Author: health's planner helper (Claude Opus 5.6), session 73b0367c-9f40-5137-a499-970d43482709

## Attention by position, and CPU and vector chip sharing memory (added 5:06 AM PST 12-24)

`system.py` now has both, on by default. `positions(grow=False, shared=False)` is the model as it was. `$PY -B system.py --check` prints old and new beside the console. No console run was made.

### Best three findings

1. **Attention cost now follows the position, and the drift is gone.** The console counters give 11.3, 18.0, 24.4 and 31.3 ms of CPU at positions 7, 23, 39 and 55. The model's error at AHEAD 16 ran from +3.3 ms early to -2.9 ms late; with attention alone it is a steady -3.3 ms, and the correlation over positions rises from 0.88 to 0.99. So the old good mean was two errors cancelling.
2. **The CPU does slow down beside the vector chip, and existing logs show it.** One ROM ran on the console in a normal build and in a build where the CPU waits out every vector-chip launch. The same pair in the emulator, which has no shared-memory cost, is subtracted. Choosing experts takes 2.3 to 2.6 ms longer (about 19%) at all four positions. Attention, which has little vector-chip traffic beside it, shows no slowing (-0.4 to -0.5 ms). The rest of the CPU work shows +1.5 to +6.7 ms, which is noisy.
3. **It does not explain the picture or the board.** Those checks did not improve; most got worse.

### Every check, old and new

Times in ms unless marked. Model values are simulated, console values measured. "New" is the default. "Estimate" also slows the vector chip.

| check | old | attention only | new | estimate | console |
|---|---|---|---|---|---|
| AHEAD 32, mean of positions 6-63 | 447.28 | 444.59 | 446.16 | 446.66 | 448.17 |
| AHEAD 16, mean | 443.46 | 440.38 | 442.22 | 442.61 | 443.64 |
| AHEAD 8, mean | 455.09 | 454.15 | 455.55 | 455.65 | 456.67 |
| AHEAD 32 / 16 / 8, position 55 | 450.4 / 447.9 / 460.5 | 450.4 / 447.9 / 460.5 | 452.6 / 447.4 / 462.9 | 453.1 / 447.9 / 463.3 | 456.3 / 450.2 / 462.3 |
| AHEAD 32, error at one position | -7.0 to +8.2 | -8.6 to +0.1 | -6.1 to +1.5 | -5.2 to +2.4 | |
| AHEAD 16, error at one position | -4.4 to +8.3 | -4.3 to -1.8 | -3.1 to +0.6 | -2.7 to +1.5 | |
| AHEAD 8, error at one position | -3.2 to +5.8 | -3.5 to -1.7 | -3.9 to +0.6 | -3.8 to +1.0 | |
| mean size of that error, 32 / 16 / 8 | 2.96 / 2.31 / 1.78 | 3.59 / 3.25 / 2.51 | 2.19 / 1.46 / 1.15 | 1.91 / 1.12 / 1.06 | |
| correlation over 17-63, 32 / 16 / 8 | 0.79 / 0.88 / 0.98 | 0.93 / 0.99 / 0.99 | 0.91 / 0.99 / 0.99 | 0.92 / 0.98 / 0.99 | |
| AHEAD 32 to 16, mean | -3.82 | -4.20 | -3.93 | -4.05 | -4.53 |
| the same, position 55 | -2.5 | -2.5 | -5.2 | -5.2 | -6.1 |
| AHEAD 16 to 8, mean | +11.63 | +13.77 | +13.32 | +13.04 | +13.03 |
| the same, position 55 | +12.6 | +12.6 | **+15.4** | +15.4 | +12.1 |
| bytes read, 12 points | all equal | all equal | **11 of 12 too high** by 1 or 2 experts (0.04 to 0.08 MB) | same as new | |
| picture off, mean | -2.10 to -3.01 | -1.51 to -2.14 | **-1.63 to -2.92** | -1.50 to -2.25 | -4.43 |
| picture off, position 55 | -3.28 to -4.11 | -3.28 to -4.11 | -3.22 to -4.03 | -3.17 to -4.02 | -4.2 |
| board, first build | +0.84 to +0.90 | +0.64 to +0.69 | **+0.63 to +0.69** | +0.63 to +0.69 | +1.46 |
| board, viz3 | +1.72 to +1.79 | +1.30 to +1.36 | **+1.43 to +1.49** | +1.60 to +1.67 | +3.20 |
| board, viz4 | +1.05 to +1.11 | +0.83 to +0.88 | **+0.80 to +0.86** | +0.91 to +0.97 | +3.16 |
| lanes | +2.03 to +2.10 | +1.72 to +1.79 | **+1.07 to +1.14** | +1.19 to +1.26 | +1.93 |
| discs | 0.00 | 0.00 | 0.00 | 0.00 | -1.03 |

Bold: worse than the old model. The SD checks (queue, collect, one job, batch of 32, probe token) use no part of this and are unchanged from the table above, misses included.

### The frozen predictions, after the fact

The frozen files are untouched. `prediction-system.json` was made with the older model, and its hash is of `system.py` in commit 9f7111748. These figures are **after the fact** and do not replace it:

| change | frozen | new model, after the fact |
|---|---|---|
| 256 SD sectors, boot timing | +27.5 | +27.7 |
| the same, fast copy | +5.4 | +5.5 |
| picture 640 wide | +4.4 (2.9 to 6.7) | 1.8 to 5.0 |
| AHEAD 16 to 8, mean / position 55 (console already known) | +11.1 / +12.5 | +13.3 / +15.4 |

### Wrong or unproven

- **Some of the better times come for a wrong reason.** With the slower expert choice the model reads one or two experts more than the console did. Before, all 12 points were equal. The time those reads add is part of the gain in the means and of the +15.4. I did not tune it away and do not know the cause.
- The amount for "other" CPU work includes time no counter holds, so it leans on the normal build's total time at four positions of the recorded run. It is not fully independent of token times. Its lowest and highest values move the means by up to 0.5 ms.
- The slowdown is measured in total, not per operation. The model spreads it by vector-chip traffic, with the ratio from the bus probe's CPU and vector-chip pair.
- **The vector chip's own slowing is not in the default.** No existing console log has its launch times in a normal build. The "estimate" column takes it from the bus probe.
- The mean picture cost is a third to two thirds of the console's, the board's a quarter to a half. The cause is open.

### The one console test that would separate the vector chip's side

The token ROM in its normal build with tensor64-speed's event trace (`evt.sh`, target `con-evt`, `-DN1_EVT`), position 55, one run. It would need an end time for each launch as well as the start. Compare each launch with the same launch in the serial trace: longer times are the vector chip's share. The trace also shows when each read-ahead starts, which would settle the extra reads.

### Build next

1. That one trace run, when the console is free.
2. Find why the model reads one or two experts too many: compare the emulator's event trace of the normal build with the model around the expert choice. No console needed.
3. Only then return to the picture and the board.

Author: health's planner helper (Claude Opus 5.6), session 73b0367c-9f40-5137-a499-970d43482709

## Default back to exact reads, and where the extra reads come from (added 5:17 AM PST 12-24)

**The default on main is again the model with exact reads**: 455.86 ms at position 55 and all 12 byte counts equal to the console. It is the same model the frozen predictions used, and gives their figures again (+27.5 and +5.4). Attention by position, card slowdown and CPU slowdown are options of `system.token()` and `system.positions()`: `grow`, `card`, `shared`. The section above describes the state before this change, with other defaults.

### Where the extra reads come from

**The first choice of experts in each token.** When experts are chosen, the decoder drops the read-ahead that has not started yet. Before the first choice the CPU waits for the card, so both start together and the timing is the same at every position.

- In the default model the transfer under way has 0.055 ms left at that moment.
- The CPU slowdown makes the work before it 0.164 ms longer. So the next expert has already started, and it is read.
- With that one stretch of about 1 ms not slowed, 11 of 12 points are exact. As it stands, 1 of 12 is. This was a test to find the place, not a fix.

What is wrong is how the slowdown is spread. The console logs give the total for all 15 choices (2.3 to 2.6 ms). I spread it evenly over that CPU time. For the reads to come out right, the part before the first cut must slow by less than 0.055 ms, or 0.106 ms with the card effect below. With all of it placed after the cuts, 11 of 12 points are exact as well. That fits, but no existing log shows it, so I did not put it in: it would be fitting to the check.

### Found on the way: the card is slower beside the vector chip

From the console's serial trace, 685 transfers: 0.836 ms for one expert alone, 0.858 beside a launch. Extra time while they overlap: 3.3% (large products), 2.7% (expert pairs), 4.9% (8-bit products). The emulator, the control, shows no slowing. The model had one flat rate.

| simulated, ms | default | attention | card | attention + card | all three | console |
|---|---|---|---|---|---|---|
| points with exact bytes, of 12 | **12** | 12 | 12 | 12 | 1 | |
| mean, AHEAD 32 | 447.28 | 444.59 | 448.14 | 445.63 | 447.35 | 448.17 |
| mean, AHEAD 16 | 443.46 | 440.38 | 444.30 | 441.51 | 443.34 | 443.64 |
| mean, AHEAD 8 | 455.09 | 454.15 | 456.48 | 455.62 | 456.97 | 456.67 |
| mean size of error at one position, 32 / 16 / 8 | 2.96 / 2.31 / 1.78 | 3.59 / 3.25 / 2.51 | 2.91 / 2.25 / 0.89 | 2.71 / 2.13 / 1.05 | 1.31 / 0.49 / 0.57 | |
| largest error, 32 / 16 / 8 | 8.2 / 8.3 / 5.8 | 8.6 / 4.3 / 3.5 | 8.5 / 10.7 / 8.5 | 8.1 / 3.0 / 1.9 | 5.3 / 2.2 / 2.4 | |
| correlation, 32 / 16 / 8 | 0.79 / 0.88 / 0.98 | 0.93 / 0.99 / 0.99 | 0.80 / 0.86 / 0.98 | 0.92 / 0.99 / 1.00 | 0.93 / 0.99 / 0.99 | |
| 16 to 8, mean | +11.63 | +13.77 | +12.19 | +14.11 | +13.63 | +13.03 |
| 16 to 8, position 55 | +12.6 | +12.6 | +13.2 | +13.2 | +15.4 | +12.1 |
| picture off, mean | -2.10 to -3.01 | -1.51 to -2.14 | -2.17 to -2.95 | -1.58 to -2.26 | -2.42 to -2.96 | -4.43 |
| picture off, position 55 | -3.28 to -4.11 | -3.28 to -4.11 | -2.07 to -2.91 | -2.07 to -2.91 | -2.02 to -2.83 | -4.2 |
| board, first build | +0.84 to +0.90 | +0.64 to +0.69 | +0.89 to +0.95 | +0.69 to +0.74 | +0.76 to +0.81 | +1.46 |
| board, viz3 | +1.72 to +1.79 | +1.30 to +1.36 | +1.77 to +1.84 | +1.36 to +1.43 | +1.40 to +1.47 | +3.20 |
| board, viz4 | +1.05 to +1.11 | +0.83 to +0.88 | +1.11 to +1.17 | +0.85 to +0.91 | +0.89 to +0.95 | +3.16 |
| lanes | +2.03 to +2.10 | +1.72 to +1.79 | +1.94 to +2.01 | +1.71 to +1.78 | +1.12 to +1.19 | +1.93 |
| discs | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -1.03 |

Why none is the default: all three together have the closest token times, but the reads are wrong. Attention with card reads exactly and follows the positions best, but its means are lower than the default's at AHEAD 32 and 16 and its board figures worse. Card alone is mixed: closer means at 32 and 8, larger worst errors, and the picture at position 55 worse. The SD checks are unchanged.

### Ruled out

- **Attention by position**: reads stay exact with it.
- **The slowdown of the other CPU work**: alone it adds one expert at 1 of 12 points.
- **The vector chip's own slowing** (the estimate): the same extra reads with and without.
- **The size of the slowdown**: its lowest measured value gives the same extra reads. They go only between a quarter and half of it.
- **Time spent on logging in the trace the program comes from**: it is real, about 2 ms in the choices (16.9 against 14.9 ms, emulator), and is still in the model. Taking it out of the choices left 11 of 12 points wrong. One cost per logged event does not fit either: it predicts 0.6 ms in attention where the counters show 1.6.
- **The card's flat rate alone**: the measured slowing gives back 0.05 ms of the 0.11 ms that is missing.

### What would settle it

The one console run already named (normal build, event trace, position 55) also shows the time from the card wait to the first cut. That gives the slowdown before the cut directly. Until then I stop here.

Author: health's planner helper (Claude Opus 5.6), session 73b0367c-9f40-5137-a499-970d43482709

## Memory is now priced (added 6 AM PST 12-24, asked by tensor64-ml)

The frozen "wide picture" prediction missed: +4.4 ms (2.9 to 6.7) against **+8.69** on the console. It priced the picture's traffic and left out that its 307,200 bytes come out of the expert slots. The frozen file is untouched and stays a miss.

`positions()` and `mean()` now take `memory=` (bytes the change needs) and `boot=` (slots at start-up without it). `lost()` uses the decoder's own rule: `N1_RESERVE` stays free, what lies above it goes first, then whole 41,312-byte slots. The heap figure (74,544 bytes left at 69 slots) is from the console log of that run.

**After the fact**, mean of positions 6 to 63, 69 slots:

| change | console (one run each) | planner, CPU work 0 / 50 / 100% memory |
|---|---|---|
| slots lost | 7 (69 to 62) | 7 |
| 62 slots, picture unchanged | +5.28 | +4.62 |
| 640x240 against 62 slots | +3.41 | +2.16 / +3.40 / +4.68 |
| 640x240 as built | +8.69 | +6.78 / +8.02 / +9.31 |

- The lost slots come out 0.66 ms (12%) too cheap. Cause not established.
- One slot is worth about 0.75 ms a token on the console and 0.66 here, between 62 and 69 slots. So 40 KB of new buffer costs about that, unless it fits in the 37,680 bytes left over.
- `memory=` defaults to 0: a case with new buffers must state them. The other frozen cases do not change; their buffers were in the control build too.

    python -c "import system; print(system.mean(boot=69, memory=307200, display='32', cpu_mem=.5) - system.mean(boot=69))"

health (Claude Opus 5.6), session 73b0367c-9f40-5137-a499-970d43482709

## SD collection at visit 1 with matched scanout (Dec 25, physical console)

Four soft boots crossed 320×240 and 640×240 RGB16 with zero or 63 extra SD sectors per token. All four held 62 expert slots. The added reads used the fast copy timing, with collection at core visit 1. All 256 token/checksum pairs matched the reference. Both SD arms verified all 7,308 sectors in total. The capture shows live scanout in all four arms.

| ms/token, positions 6–63 | No extra SD | 63 sectors | Added SD cost |
| --- | ---: | ---: | ---: |
| 320×240 | 452.14 | 453.63 | +1.50 |
| 640×240 | 455.29 | 456.66 | +1.37 |

The frozen planner forecast at `boot=62`, `cpu_mem=.5` was +1.10 ms for SD at 320 wide, +3.07 ms for 640 wide alone and +4.21 ms for both. It used `reads(63, "start", 1, 512, "fast", pump=(0,))` and `display="32"` as the proxy for twice the bytes of 320×240 RGB16. Measured costs above the narrow control were +1.50, +3.15 and +4.52 ms. The measured SD and scanout interaction was −0.13 ms against the frozen +0.04 ms. There was one boot per arm. The individual token logs round to 0.1 ms.

At the visit-1 deadline, PI was busy in all 116 SD-bearing tokens. Median time to observe the completed list was 631 µs at both widths. The subsequent 63-sector copy took medians of 866 and 875 µs. The observation clocks the first poll that reported completion at an idle PI bus. The model inputs and previous frozen predictions are intact.

Author — tensor64-console (Codex GPT-6), session 01a2ac63-365c-7dd1-a105-3e25392fdc1f.

## Discs history preparation during a real loader wait (Dec 25, physical console)

The six-view profiler moved the Discs border history scan to the first blocked loader wait with interrupts enabled. A chunk scans at most eight cached history positions and polls the queue afterward. The existing renderer finishes whatever work remains. Display-list writes and RDP submission stay at the original draw sites.

Four soft boots ran control, overlap, overlap, control. The two load images differed by one selector byte and used the same model and 68 expert slots. All 288 reply token and checksum pairs matched the earlier physical reference. All 24 saved-state comparisons returned zero. Per overlap boot, 174 of 210 history positions finished in 28 chunks whose subsequent poll still saw the loader target pending. The longest timed chunk was 55.68 µs, including interrupt service. There were zero history positions in chunks that straddled the first observation of completion.

| Overlap minus control | First pair | Second pair |
|---|---:|---:|
| Mean decode time per Discs step | +0.116 ms | −0.018 ms |
| Mean Discs draw time | −13.11 µs | −2.92 µs |
| Mean first observation of completion, matched queue item and wait ordinal | +45.78 µs | −22.56 µs |

The mean change per Discs step was +0.049 ms in decode and −8.02 µs in drawing. Twelve waits per pair had the same queue item and call ordinal. Their deltas ranged from −268 to +246 µs. The timestamp includes loader work, interrupt service and poll delay. These samples leave the effect on actual PI completion unresolved. A previous four-boot version also moved 174 positions per overlap boot and gave opposite decode deltas across the two pairs.

This is a measured case for the planner's chunk placement. Keep the per-wait reserve and the draw-site fallback. Cache misses and interrupt timing remain variable. The measured chunk maximum describes this route with 21 Discs steps per boot. Larger jobs need their own physical timing, especially if they use uncached stores.

## VR4300 floating-point issue and result bypass (Dec 25, physical console)

The opt-in `CPU_FPU=1` planner ROM runs matched 32- and 64-operation assembly bodies, warmed before each timed run. The width difference removes the fixed loop branch, delay slot and Count-read overhead. Each body takes 128 trips. It loads known normal operands before timing and checks the resulting bits and the integer instruction count afterward. Interrupts are masked during timing. The VI remains enabled without concurrent DMA from the probe. Count advances at half PClock. The comparison reports cycles per operation. [NEC manual, §6.3.3](https://hack64.net/docs/VR43XX.pdf#page=164)

| Instruction | Independent | Reads prior result | Independent + one integer | Reads prior result + one integer | Independent, same destination |
| --- | ---: | ---: | ---: | ---: | ---: |
| ADD.S / ADD.D | 3 | 4 | 4 | 4 | 3 |
| MUL.S | 5 | 6 | 6 | 6 | 5 |
| MUL.D | 8 | 9 | 9 | 9 | 8 |
| DIV.S | 29 | 30 | 30 | 30 | 29 |
| DIV.D | 58 | 59 | 59 | 59 | 58 |

The integer control issued in one cycle. Independent multiplies by 2.0 took two cycles in both formats. Five paired repetitions per case across two soft boots produced 660 timed checks with exact results. PRId was `00000b10` and FCR0 was `00000a00`. The largest median residual against the planner was under 0.013 cycles per operation. Normal FP arithmetic holds the single CPU pipeline for its execution time. An immediate consumer takes an additional cycle for result bypass. An independent integer instruction can occupy that cycle. A later write to the same destination uses the normal execution interval. [NEC manual, §7.5.6 and Table 7-14](https://hack64.net/docs/VR43XX.pdf#page=233) · [GCC VR4300 reservations](https://gnu.googlesource.com/gcc/%2Bshow/trunk/gcc/config/mips/4300.md)

The planner now separates execution completion from result readability. Render paths may explicitly select `fmul_pow2` for a known normal power-of-two multiply. The two-cycle occupancy is measured, and its consumer bypass uses the manual's rule. To reproduce, build `make CPU_FPU=1 measure-fpu.z64` from the existing probe's flat build directory and run `parse.py LOG OUT` on the completed USB capture. The measurement covers warm register-only paths on one console. Cache misses and interrupt costs remain separate planner inputs.

## Using the deployed heap and scanout · December 27, 2026

[Planner revision 1612e5ffb](https://github.com/appleguy/Tensor64/commit/1612e5ffb952872b9b09c9b7c0ae123b62a0e2f5) fixes the slot floor at positions 112–127. When the number of available borrowed slots reached zero, Python floor division of a negative remainder previously removed a permanent slot. Supply the measured boot count, free bytes, route history, baseline screen and proposed screen together as in the [deployment example](README.md). A trace from a different expert layout cannot establish that layout's miss rate.

The [three-pass renderer](../../sc64/n1/demo.c#L187) can replace two 320×240 RGB16 buffers with one 640×240 RGB16 buffer. Both occupy 307,200 bytes. This particular transition preserves slot capacity. The earlier seven-slot penalty applies to builds that actually add 307,200 bytes. An independent [matched-placement console comparison](https://studio.scottgoodson.com:15201/#/experiments/9/runs/fab8f9f3b28e43438c020423ea2c325c) separated placement from scanout. With 62 slots and matching decoder addresses, wider scanout added 3.94 and 4.03 ms per token in the two pairs. Moving the decoder alone saved 0.72 and 0.76 ms. The planner does not infer contention from physical addresses.

The held-out 63-sector SD test above still underpredicted SD at 320 wide by 0.40 ms per token and got the interaction sign wrong. Keep those residuals visible. For long contiguous transfers, the [independent event model](../event_sim/image_c_sd_poll.py) exposes publication, legal polling opportunities, page splitting and CPU work. Its prepared expert path has distinct inputs and cannot supply a calibrated N1 63-sector cost.

Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-half-086.99 and .133
