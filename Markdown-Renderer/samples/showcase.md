# Beautiful text, surprisingly small

Clean English needs **good spacing**, *subtle emphasis*, real punctuation and crisp edges. This renderer uses hinted glyphs, optical kerning and [small C code](https://github.com/mcufont/mcufont).

## Keep the expensive work offline

- **Pre-rasterize** fonts into 4-bit antialiased glyphs.
- **Wrap words** with predictable baselines and clear paragraph rhythm.
- **Stay portable** without a font parser or localization stack.

## A tiny public interface

```c
t64_canvas c = { .rgb=pixels, .width=1920, .height=1080, .stride=5760 };
t64_render_markdown(&c, markdown, length, &report);
```

| Goal | Implementation | Outcome |
| :--- | :--- | :--- |
| Quality | FreeType hinting | Crisp letters |
| Footprint | Compressed fonts | Compact C |

Final details: `inline code`, **strong type**, “smart quotes”, ellipsis…, arrows →, and ✓.
