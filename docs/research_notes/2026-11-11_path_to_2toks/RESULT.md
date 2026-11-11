Changed: Phases 1–2 landed the resource ledger, full lever inventory and exact-weight lossless screen; 56,480 host tile round-trips passed, worst-route stream bytes fell 14.395599%.
Verify: cd /Volumes/NVM/AI_Coding_Projects/Tensor64 && python3 docs/research_notes/2026-11-11_path_to_2toks/reproduce_ledger.py; /Volumes/NVM/AI_Agent_Runtime/python/default/bin/python3 -m codesign.tick_e2e.analyze_ring_prefetch
Measured: trained physical 778.213142 ms/token; 13,765,338 PI-window B/token; 17.885698 ms PI wait; 91.641346% software chain-window coverage, exclusive resource utilization unknown.
Modeled: Tick 774.088896 ms/token, PI 708.197120 ms (91.487828% demand/cadence); PI-zero 456.607936 ms; 25,618 unpriced events/token; not a physical bound.
Next: price the measured lossless sizes, legal packed-ring residency and mixed-precision candidates with the tested add-only Tick extension.
