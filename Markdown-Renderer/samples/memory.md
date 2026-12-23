# Eight reads for one token

Follow a single phrase through Tensor64. The green text on the screen is what the model writes. The eight small tracks above it show where the model looked in memory on its latest step.

## Try the opening of a story

> Once upon a time there was a little

The model reads this opening in ten pieces. "Once" starts with an `O`, then `nce`. A space can belong to the next piece. The last two pieces are " a" and " little".

| Piece consumed | Active tracks | What changed |
| --- | --- | --- |
| O | 0 | No pair yet |
| nce | 1 | The first pair is complete |
| up | 4 | Three longer lookups join in |
| on | 8 | The last four pieces now fit |

## Follow the yellow tick

The yellow track uses just the newest pair. Each piece has one of 2,048 IDs. At the end of the phrase, the pair has IDs 258 and 1,576. The pair chooses row **529,960**.

```
258 * 2048 + 1576 = 529960
```

That is about one eighth of the way through 4,194,304 rows. The track has sixteen bins. Two rows can share a tick.

## Why seven more tracks?

Three green tracks use the last three pieces. Four white tracks use the last four. Each has its own recipe for turning a sequence into a row number. Two different phrases can land in the same row in one bank and separate in another.

On the cartridge, the rows contain learned numbers. The console reads them from the SD card, combines them with the current state and applies a learned multiplier. The green bar marked **GATE** shows that multiplier.

> A large gate can amplify an unhelpful value. Only the reply tells us whether the model found something useful.

When the console skips ahead using a saved state, the monitor waits for the next calculation.

---

Author / tensor64-astra / Codex GPT-6 / thread 01a2a02d-188f-7072-8a40-56d58a46bc11
