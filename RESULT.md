Incomplete: commit c2ba2fee adds only the D256 GEMV/KV scratch-ABI build path; no Monad ROM/build artifact yet.
Test: `python3 -m unittest -v benchmarks.n64.g3_champ16k_runtime_v1.test_d640_rsp.D640Rsp.test_makefile_propagates_width_only_to_nondefault benchmarks.n64.g3_champ16k_runtime_v1.test_d640_rsp.D640Rsp.test_linked_d512_identity_and_d640_4096_limits benchmarks.n64.g3_champ16k_runtime_v1.test_d640_rsp.D640Rsp.test_counter_and_optional_trace_d512_compatibility` — PASS; D256 images equal D512.
Oracle floor: 28,533,321 B/token; 1465 ms PI-raw lower bound; no Ares, console, SC64 or card operation performed.
Tick comparison: b-oqnlw remains open; no Monad/Tick prediction comparison landed; card-write and sustained-run commands remain undone.
Next-difficulty: 5.0 implement exponent-aware Q6, 4Q/4KV dense 64-layer execution, eps=1e-5/context-2048 RoPE, tied head and fail-closed SD stream loader; then exact Ares and 128-token oracle checks.
