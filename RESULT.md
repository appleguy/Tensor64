Incomplete: b-17tn6 Monad full-context run awaits explicit go from tensor64-lead; slice 3 remains later.
Slice 1: ROM reached END; all 7 kernels compared with Tick; four W4 max_err failures sent to lead; all IRQ handoffs returned.
Commits: 754ba47b..138bbb89 (note 13696f63; runner fix ee9ff599); source e04969d1.
Test: make test && make PASS; offline capture parse PASS; git diff --check PASS.
Next-difficulty: 3.0 — Monad awaits lead authorization; quantized checks remain later.
