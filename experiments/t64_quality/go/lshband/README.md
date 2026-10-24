# lshband (Go)
Parallel replacement for the exact-hash + LSH banding block of `../../g2_dedup_v2.py` (single-threaded numpy
`np.unique` argsorts over ~150M signatures, ~30+ min). Reads the pass-A scratch `.npz` files (sig N x 14 uint64,
ex N uint64), writes `exact_dup.npy`, `canon_exact.npy`, `near_dup.npy`, `canon_near.npy` with identical semantics
(first occurrence survives; canon = global position of the survivor; -1 = none).
Enable in dedup with `T64_GO_LSH=<binary>`. Parity test: `test_parity.py` (numpy reference on a file subset).
Build: `go build -o lshband .`
