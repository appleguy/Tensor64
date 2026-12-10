# C2K-v2 proxy trainer

The retained C2K-117M trainer remains the default. Use `--proxy` for
paired C2K-v2 training; use a fresh output directory per arm.
The baseline has the production architecture, but every proxy uses the same
memory-efficient construction path and data stream so the baseline is paired
with the ablations. Its initialization is not the production trainer's.
Presets share 524,288,000 tokens (32,000 steps, batch 1, context 512, accumulation
32), the existing C2K corpus, recurrence from step zero, and QAT from 80%.
They use eager PyTorch, CPU Engram tables and Adam state, saved activations
offloaded to CPU, and a 2,464 MiB CUDA allocator cap. The launcher accepts only
the UUID of the RTX 3070 in physical slot 1 for the presets.

```sh
# From the deployed repo root on Flux, using the existing training venv.
hostname
uname -s
nvidia-smi -i 1 --query-gpu=uuid,name,memory.free --format=csv,noheader
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)"
python -m scripts.train_c2k_canonical --proxy engram \
  --mix-json "$C2K_MIX_JSON" --val-bin "$C2K_VAL_BIN" --out-dir "$ENGRAM_RUN_DIR"
```

| Arm | Change from baseline |
| --- | --- |
| `baseline` | Five groups, two physical layers per group, two passes; ten F640 experts, top-1; 4 bigram and 4 trigram heads at 8 bits. |
| `engram` | One exact bigram head (4,196,352 rows including sentinel pairs), one hashed trigram and one hashed 4-gram head (4,194,319 realized rows each), 8 bits throughout. |
| `top2-e20-f320` | Twenty F320 experts, top-2. Same expert payload and active width with an extra 51,200 router parameters and normalized top-2 weights. |
| `sticky` | Add 0.02 times the NLL of the current router probability assigned to the previous token's hard picks. Compare hard adjacent reuse against the baseline at the same CE window. |
| `loops-22223` | Move to 22 recurrent layer steps and narrow shared F704 to F448 so core MACs stay below baseline. Pair with `control-f448` to isolate the added tail loop. |
| `loops-12223`, `loops-11223` | Move recurrence toward the end with the original widths. 20 and 18 layer steps, respectively. |
| `groups-6x2` | Six groups × two physical layers × two passes. Shared F728, experts F512, 117,316,096 dense params vs. baseline 117,318,144 (−0.00175%). This is a parameter match to rounding, not a compute match. |
| `control-f448` | Baseline recurrence with shared F448. |

`--arch-json` takes a partial architecture override with a nested
`engram_v2` object. `orders`, `rows`, and `heads` specify tables in order;
`heads` and `rows` also accept a scalar to broadcast. For `exact_bigram: true`,
order 2 needs one head and exactly `vocab * (vocab + 1)` rows; its address is
`previous * vocab + current`. Hashed row requests are rounded up to a prime.
EOS opens a new Engram document, and the vocabulary-sized sentinel supplies
missing or pre-document history. This does not change the legacy attention
mask.

`eval-step*.json` and `metrics.json` hold held-out `val_ce_layout` at full
arm depth and hard `val_adjacent_reuse` over the same validation prefix
across arms, steps and resumes. The latter is the share of current hard
expert picks present in the prior token's picks, averaged over the routers.
`engram-observations.jsonl` stores exact coalesced optimizer row-write
histograms, observed dominance from a deterministic 1/1,024 row sample,
norm drift on 4,096 uniform rows per table and a sampled gate ablation.
Single-lookup rows are reported separately from the unweighted mean
dominance. `engram-row-updates.npz` holds the latest exact row-aligned counters.
Telemetry identifies its restart segment; resumed observations count from the
resumed step, not from the beginning of the run.

For `--resume`, re-run the same command with that flag. Keep `latest.pt`
and `engram.pt` together. Both carry the optimizer step and the loader state
is restored. Archives are separate matched `ckpt-*M.pt`/`engram-*M.pt`
pairs without optimizer state, for export. Baseline-size runs use roughly
11 GB for the active resume pair, 2 GB per archive, and temporary space for
one more resume pair during checkpoint writes.

```sh
python -m scripts.export_c2k_engram --checkpoint "$ENGRAM_RUN_DIR/latest.pt" \
  --engram-checkpoint "$ENGRAM_RUN_DIR/engram.pt" --bits 8 \
  --out "$ENGRAM_RUN_DIR/export-int8"
```

Use `--bits 4` for 4-bit output from the same weights. This is a HOST pack
of the Engram tables and auxiliary weights, not a complete console model.
Dense-width-64 row encoding is byte-identical to the fixed CDB3 row ABI at
4/8/16 bits, but the variable-layout manifest needs a matching runtime
consumer. The fixed CDB3 exporter and console schema are unchanged.
