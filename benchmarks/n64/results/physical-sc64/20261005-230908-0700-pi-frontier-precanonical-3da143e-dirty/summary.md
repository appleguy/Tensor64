# Tensor64 physical SC64 capture

- Captured: `2026-10-05T23:09:17.029990-07:00`
- Schema: `7`
- Telemetry payload: **validated-complete**
- SC64 serial: `SC64A9NQ69`
- Firmware: `v2.20.2`
- Git: `c6202d19f6f1888d53d3534afd0f5c253eddf1ad` (dirty working tree)
- ROM SHA-256: `fa9f1770a05232d203adb04d8ddc0308c8aa0fe0cec0fc5127415899f79c57c6`
- Console revision: `unknown`
- Expansion Pak: `yes`
- PI FIFO flags before / after: `Read wait` / `Read wait`
- Cart voltage before / after: `3.29` / `3.29` V
- Cart temperature before / after: `38.1` / `38.1` °C

## Completion

- `pi_frontier_sc64_baseline`: **passed**
- `pi_frontier_candidate_burnin_1`: **passed**
- `pi_frontier_candidate_burnin_2`: **passed**
- `pi_frontier_candidate_burnin_3`: **passed**
- `pi_frontier_candidate_burnin_4`: **passed**
- `pi_frontier_candidate_burnin_5`: **passed**
- `pi_frontier_candidate_burnin_6`: **passed**
- `pi_frontier_neighborhood`: **passed**
- `pi_frontier_candidate_burnin_100`: **passed**
- `pi_frontier_search`: **passed**
- `pi_calibration`: **passed**

## Last live checkpoint

`live checkpoint: sequence=525 stage=startup(1) current=100 total=63 detail=84348673 tick=724411802 log_sequence=85 flags=0 phase=startup current=100 total=63 detail=84348673`

## Notes

Complete constrained PI frontier reliability run; all six neighborhood burn-ins plus path100 clean. ROM manifest built at 3da143e with tracked dirty state, so preserve as useful noncanonical evidence only; clean current-main repeat required before promotion.
