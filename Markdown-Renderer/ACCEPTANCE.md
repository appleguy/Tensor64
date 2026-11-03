# Visual acceptance: Tensor64 Markdown renderer

**Verdict (HOST only):** the renderer meets its committed product claim for English
answers at 1920×1080 and above: layout, hierarchy, code/table/list styling, smart
punctuation and deterministic output are all reproducible. Three concrete defects and
one product gap remain, listed with priorities at the end. There is **no N64
(physical or emulator) evidence** in this document.

All numbers below were produced from a clean export of committed `HEAD`
(`c4b82e2c`, renderer sources unchanged since `e48a31f0`) into a scratch directory, so
they are not affected by Runtime's in-progress working-tree edits to `renderer.c`,
`markdown.c` or `tests/`.

```sh
git archive HEAD Markdown-Renderer | tar -x -C "$SCRATCH"
cd "$SCRATCH/Markdown-Renderer" && make test demo
```

## 1. Verified baseline (HOST)

| Check | Result |
| --- | --- |
| `make test` native binary | `PASS inline/style/UTF8/wrapping/guard/render` |
| `make test` Python suite | `Ran 10 tests ... OK` (2/2 in older notes is stale) |
| `make demo` exit | `0` |
| Demo metrics | `lines=23 glyphs=707 clipped_runs=0 content_bottom=1043 overflows=0`, `render_avg_ms=1.900` (single pass) |
| `preview-1920x1080.png` SHA-256 | `7ae3f2ba1509db5f58159f57402528607a37eaf20a19249f789af27d1b94089c` |
| `samples/reference-1920x1080.png` SHA-256 | identical to the line above (byte-identical render) |

The 1.9 ms figure is one pass on a busy host and is **not** a latency distribution or
a target-device number.

## 2. Second realistic fixture

`samples/tensor64-answer.md` (2,275 bytes) is a representative Tensor64 status
answer: H1 + H2 headings, bold/italic inline runs, blockquote, ordered list, task
list, pipe table with alignment, fenced C block, a 140-character URL, one
68-character unbreakable token, and curly quotes / ellipsis / em dash / arrows / check
mark. It is the fixture this issue was missing; `showcase.md` alone did not exercise
wrapping of long links or an unbreakable sentence-length token.

| Render | Metrics | Exit |
| --- | --- | --- |
| 1920×2400, `--repeat 10` | `lines=59 glyphs=1832 clipped_runs=0 content_bottom=2315 overflows=0`, 3.317 ms/render | `0` |
| 1920×1080 | `lines=59 glyphs=1832 clipped_runs=78615 content_bottom=2315 overflows=1` | `3` |
| 1280×720 | `lines=59 glyphs=1832 clipped_runs=100918 content_bottom=2315 overflows=1` | `3` |

Determinism: two independent renders at 1920×2400 both produced SHA-256
`6a2e2887c8775a9670744428086dca4ac89713096d8f7704aefccc43b7dba607`.

Overflow is reported honestly (exit `3`, `overflows=1`, non-zero `clipped_runs`),
never silently dropped.

## 3. Pixel-geometry audit

A zlib-only PNG decode plus per-row ink extents (no glyph recognition) on the renders
above:

| Render | Ink left / right | Margins | Edge ink | Ink bands |
| --- | --- | --- | --- | --- |
| reference 1920×1080 | 370 / 1549 | 370 / 370 | none at row 1079 or cols 0,1919 | 17, gaps 12–50 px |
| answer 1920×2400 | 370 / 1549 | 370 / 370 | none | 37, gaps 4–50 px |
| answer 1280×720 | 50 / 1229 | 50 / 50 | none at cols 0,1279 | 14 |

- The editorial measure is a centred 1180 px column (`width-96`, capped at 1180), and
  every rendered line stays inside it, including the long URL and the unbreakable
  token. There is no horizontal overflow and no ragged left edge.
- The 4 px minimum band gap appears only inside tightly-set lists; body paragraphs and
  block spacing are visibly larger. No overlapping glyph bands, no zero-gap pairs.
- Code fences, table fills and rules are contained within the measure and alternate
  cleanly (`#EBF0F3` code, `#F0F4F5`/`#E3ECF1` table rows, `#CED8DC` rules).

## 4. Typography and glyph coverage

Direct MCUFont probe against the pinned faces (built outside the project tree):

- Native glyphs in body/UI/heading/bold/italic: `U+2013 –`, `U+2014 —`, `U+2018 ‘`,
  `U+2019 ’`, `U+201C “`, `U+201D ”`, `U+2026 …`, `U+2190 ←`, `U+2192 →`, `U+2713 ✓`,
  `U+00A0`. Smart-punctuation claims in `README.md` are therefore accurate.
- `t64_title48` has no `U+2713`, so a check mark inside an H1 falls back to `U+003F`.
- All seven faces fall back to `U+003F` (`?`) for `U+00E9 é`, CJK (`U+4E2D`) and emoji
  (`U+1F600`). "English" here means ASCII + typographic punctuation; accented Latin
  (`café`, `résumé`) renders as `caf?`. This is a documented-charset gap, not a crash,
  and matches `PROJECT_RULES.md`'s no-localization scope, but the README should say
  "curated ASCII English + typographic punctuation" rather than imply broader English.

## 5. Findings, priority order

**P0 — a normal-length answer does not fit 1080p, and there is no paging or scroll.**
59 lines need `content_bottom=2315`, i.e. ~2.1 screens. The caller only gets exit `3`
and a canvas clipped at the last scanline (1,180 ink pixels on row 1079 at 1080p). The
showcase fixture also fits *only* at 1080p height: it overflows at 1280×720
(`content_bottom=1043`, exit `3`), 960×540 (27 lines, bottom 1156) and 640×360
(37 lines, bottom 1459) because the measure is capped, so narrower viewports reflow
taller. Renderer-side pagination or an app-side scroll contract is required before
this is a usable answer pane on anything under 1080p.

**P1 — tables silently drop columns beyond 8.**
`markdown.c` collects at most 8 cells (`cells(first,col,8)`), with no marker in the
output or in `t64_report`. Repro: three fixtures with 2, 8, 9 and 12 declared columns;
2 columns → 1 internal rule, and 8/9/12 columns produce *byte-identical PNGs*
(SHA-256 `f62afb9e4bb5f04a27977458a9bf7e0ca75d6f95e32c2a2b85901f43b91f6da9`), i.e.
columns 9+ vanish. A 9-column Tensor64 metric table is plausible, and silent data loss
is worse than a documented limit.

**P2 — fixed preset sizes make small windows clip rather than scale.**
This is the owner tradeoff already recorded in `PROJECT_RULES.md`; the audit now
quantifies it: at a 1180 px measure the showcase is 1043 px tall at every width, so
any window below ~1080 px height loses content with no reflow escape. Options are
(a) keep crisp hinted presets and require the host to scroll/paginate, or (b) add a
small set of preset measures/heights (or a 1.25× UI face) for smaller windows. I have
not decided this; it needs an explicit owner choice.

**P3 — bottom-edge bleed when the viewport clips.**
When overflow occurs the last visible row is fully inked with no fade or cut marker.
Cosmetic, and tied to P0.

## 6. Runtime child (SCO-489) receipts

Not independently accepted here. At `c4b82e2c` the Runtime stress fixes are still
uncommitted working-tree edits (`renderer.c`, `markdown.c`, `test_preview.py`,
`test_renderer.c`), so my baseline above deliberately excludes them. Owner-side audit
reported HOST 12,000 unmatched `[` at 2.014/3.618/5.827 ms (was 4.229/20.650/72.219 ms
before the patch) with `clipped_runs=642706` and `overflow=1` unchanged, and flagged an
open risk that 32,768-byte chunk splitting can divide a UTF-8 sequence or an inline
marker pair. Acceptance of those patches remains open until they are committed with
boundary tests.

## 7. Reproduction commands

```sh
make test demo
shasum -a 256 preview-1920x1080.png samples/reference-1920x1080.png
./build/t64-md-preview --input samples/tensor64-answer.md \
  --output t64-answer-1920x2400.png --width 1920 --height 2400 --repeat 10
./build/t64-md-preview --input samples/showcase.md \
  --output showcase-1280x720.png --width 1280 --height 720   # exit 3, expected
```

Evidence labels: **HOST** = macOS/Arm host build of the C99 engine with the host PNG
exporter. No **N64**, **EMU**, **PHYS** or **CROSS-OBJECT** claim is made or implied by
this document.
