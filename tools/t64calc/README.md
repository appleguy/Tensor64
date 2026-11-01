# t64calc

Deterministic arithmetic for Tensor64 byte, bandwidth, MAC and RDRAM-tier checks. Use it instead of doing these sums in model reasoning. It checks arithmetic only; it does not prove fit or speed, and its constants carry evidence class and source.

```
go -C tools/t64calc run . pi 14795024 19.46        # 0.760279 s
go -C tools/t64calc run . rate 14795024 0.5        # 29.590048 MB/s
go -C tools/t64calc run . macs 512 128 16384 128 20 704 640   # 56557568 MAC/token
go -C tools/t64calc run . rsp 56557568 120.66      # 0.468735 s
go -C tools/t64calc run . ledger rows.json         # [{"name","bytes","class"}] -> margins to physical/strict/stretch
go -C tools/t64calc run . consts                   # pinned constants with sources
go -C tools/t64calc test .                         # includes regressions for SCO-335 reviewer arithmetic errors
```

Built for SCO-335 (2026-10-31). Retire or fold into `codesign/event_sim` if the follow-up A/B shows no decision-speed or correctness gain.
