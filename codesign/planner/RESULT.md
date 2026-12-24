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
- SD, graphics and display have constants in `model.py` but no tasks in the schedule.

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
- **Still wrong:** the model waits 3.1 ms more for experts and reads 0.4 MB more; the console read 0.1 MB less. The slot
  policy in `ahead.py` matches `ex_plan` and `n1_prefetch` line by line. Cause not found.
- No video cost is added: the calibration run showed a picture (see `measured.py`).

**Blind prediction** (`data/prediction-ahead-8.json`, no console or emulator run of it yet): `AHEAD 8` instead of 16 costs
**+12.5 ms at position 55 and +11.1 ms on the mean of positions 6 to 63**, and reads 0.76 MB more. The model overstated the
cost of re-reads last time by about 3 ms, so the measured loss may be smaller. One console run of three has read 4 ms low:
judge it on the mean.
