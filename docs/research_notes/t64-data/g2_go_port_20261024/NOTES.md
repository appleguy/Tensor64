# G2 Go port task notes

Status: incomplete; required Rust parity failed, and the write/verify stages were not ported.

Implemented an opt-in Go pass-A executable at `experiments/t64_quality/go/g2pipeline`. It streams JSONL, computes 112-permutation / 14-band signatures and normalized-text hashes, records byte offsets, and writes a NumPy-readable NPZ. The module has a small XXH64 vector test.

Inputs and oracle found: two 100,000-row G2/G3 JSONL files in the private corpus workspace and the existing Rust pipeline binary under the runtime target directory. The task's 15-minute search condition was not triggered. All generated run artifacts are isolated in `.g2g2scratch/`; see its README.

## Verification

- `go test`: PASS.
- `go vet`: PASS.
- `CGO_ENABLED=0 go build`: PASS.
- Go pass A processed 100,000 rows from `train-00014-of-00234.jsonl` in 25.29 s and the second fixture in 21.37 s (host timings, not a pipeline speed claim).
- Rust processed 100,000 rows from both fixtures. Corrected Go output for the first fixture still differs from Rust in `sig` and `ex`, first at row 14,177; `off` is equal. The earlier Go output for the second fixture differs in `sig` (first row 7) and `ex` (first row 248); `off` is equal. The second fixture was not rerun after the last lowercase correction. Required byte-identical parity did not pass, so no speed table was produced. Write/verify stages remain undone.

Test output tail:

```text
PASS
ok  t64/g2pipeline  0.007s
```

Elapsed time: approximately 7 minutes from task receipt through verification (Pacific time).

## Reconciliation note (2026-10-26, t64-codesign)

The run scratch (`.g2g2scratch/`, 20 files, 99,811,277 bytes, including the Rust oracle sidecars and the Go NPZ outputs) was moved out of Git to `/Volumes/NVM/AI_Agent_Research/research/repository-hygiene/tensor64-cleanup/artifacts-t64-data-g2go/.g2g2scratch` with a zhash list (`sha256.txt`, 20 of 20 verified after the move). The Go source is committed as the incomplete, opt-in tool described above: byte-identical Rust parity did not pass, so do not use it as the production pass A.
