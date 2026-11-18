# LFM3 scoring archive availability (t-train.25)

Read-only snapshot, 2026-11-18 UTC: the declared archive
`/Volumes/Vault/Tensor64/kd_lfm3_d1` had 29 rate entries, but only six had
a same-name nonempty final payload. Another 23 rate entries had no final
payload in this directory. One final payload (`fineweb_0000`) had no rate
entry. All seven visible finals were JSONL; no binary finals or partials
were present. [The receipt](cache_inventory.json) pins the rate log by
SHA-256 and records file sizes without reading the payloads.

A rate entry is historical scorer telemetry, not an available shard. A
nonempty file with a matching name is not verified cache coverage. This
snapshot does not establish deletion, global absence, or eligibility for
training; it does not authorize re-scoring. Do not use the 29 rate entries
as a coverage numerator.

Before admitting any recovered payload, bind its checksum and decoded row
counts to the source shard, teacher checkpoint/configuration and tokenizer,
score encoding, alignment audit, and approved, decontaminated train split.
Only then count admitted coverage. Separately, keep CE until D640 coherence
is established; the selected later experiment is scoring-based LFM3-1.7B
KD, with post-trained thinking off. This inventory does not change that
decision or authorize a launch.

Replay from the repository root:

```sh
python experiments/g2b_sft_design/posttrain/audit_lfm3_shard_inventory.py \
  /Volumes/Vault/Tensor64/kd_lfm3_d1
```
