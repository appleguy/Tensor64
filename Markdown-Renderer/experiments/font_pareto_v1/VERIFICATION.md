# Verification receipt

`bash verify.sh` completed with exit 0 on the recorded host.

- FreeType preparation: 7 fonts, 35 rasterizations, 70 packed candidates, 95 primary glyphs and 51 extra cmap coverage probes per face/size.
- `go test -race ./...`: PASS. Five checks cover packed-byte accounting and decoding at both bit depths, distance normalization, blank/collision exclusions, global versus per-size dominance, and preservation of cached input on a hash mismatch.
- `go vet ./...`: PASS.
- Offline repeat: exact `cmp` equality for `metrics.csv`, `nearest_confusions.csv`, `TABLES.md`, `pareto.svg`, `binary_assets.csv`, and the generated table within `RESULTS.md` (the whole report is compared).
- Generated records: 70 metric rows, 6,580 nearest-neighbor rows, and 110 binary-artifact manifest rows (35 raw + 70 packed + 5 contact sheets).
- Native build: single-architecture arm64 Mach-O files; effective Go flags and C arm64 disassembly inspected. See `ENVIRONMENT.md` and ignored `build/{architectures.txt,go-settings.txt,raster-disassembly.txt}`.
- Visual review: the 16 px contact sheet was inspected after shortening the zoom sample and checking all generated glyph rectangles for clipping. All five sheets generate with bounds checks enabled. The SVG Pareto plot was inspected through a Quick Look thumbnail; its source retains all axes, legend and candidate hover labels. Quick Look crops the landscape SVG thumbnail, so open the SVG itself for the complete plot.

No renderer regression claim is made: this experiment did not modify or rebuild the shared Markdown renderer. All evidence is HOST preparation and geometry evidence.
