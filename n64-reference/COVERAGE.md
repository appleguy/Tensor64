# N64 / SC64 Corpus Coverage

| Area | Current coverage | Status |
|---|---|---|
| SC64 memory architecture | Official docs + RTL inspected | Very strong |
| SC64 PI behavior | Official RTL + docs | Strong; physical timing needed |
| SC64 SDRAM locality | Exact controller source | Very strong |
| SC64 command/config protocol | Official docs | Strong |
| SC64 releases | Release metadata found | Strong metadata; binaries/hashes pending |
| SC64 hardware files | Hardware tree confirmed | Moderate |
| SC64 issues/discussions/history | Partial | Weak |
| Original Nintendo manuals | Key mirrors identified | Moderate discovery; preservation incomplete |
| VR4300 primary docs | Authoritative manual identified | Moderate |
| RSP/RDP primary material | Seed graph found | Moderate-to-weak |
| libdragon | Current archival status identified | Strong discovery; snapshot incomplete |
| Toolchains/utilities | Broad curated graph | Moderate |
| CEN64/ares internals | Repositories identified | Weak file-level extraction |
| Comparative flashcarts | Key projects identified | Moderate |
| Physical PI/RDRAM benchmarks | Sparse | Major gap |
| Logic analyzer/electrical evidence | Sparse | Major gap |
| N64 revision-dependent timing | Sparse | Major gap |

## Next acquisition priorities

1. Freeze SummerCart64 exact source revision and releases.
2. Freeze final/late libdragon source + docs/examples.
3. Acquire/index VR4300 and public redistributable primary docs.
4. Export/index SC64 issues, discussions, and release notes.
5. Extract PI/RI/SP/cache subsystem files from ares/CEN64.
6. Collect real-hardware PI/RDRAM/RI benchmark writeups and test ROMs.
7. Compare open flashcart HDL implementations.
8. Build hashes and exact-revision entries in SOURCES.json.
