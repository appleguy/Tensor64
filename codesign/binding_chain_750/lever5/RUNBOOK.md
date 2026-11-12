# Lever5: G3 T-23 w1 vs legacy, one-session physical ABBA

**For SC64 hardware-owner seat only, and only after the existing hardware owner releases its lease.** This implementation lane did not flash, touch, connect to or run the console. There is no guest 128/128 result or physical timing for w1 yet. The 10,067 production-body Ares tiles and 128-line host replay are **not** guest execution.

## Provenance and host-only gates

Default guarded G3 is already the byte-neutral **row-paired** format; this comparison is intentionally within the **legacy INT4** subfamily, isolating schedule w1 and holding the weight format fixed. The current 783.779 ms/token physical baseline uses paired and is therefore **not** arm A.

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
run=/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-gemv-vu-bound-20261112

# Must report 10,067 exact production Ares cases and 514 body cycles:
python3 codesign/binding_chain_750/lever5/audit_gemv.py --tiles 10000 --profile --out "$run/audit-full.json"
python3 benchmarks/n64/g3_champ16k_runtime_v1/test_paired_gemv.py
env T23_PROFILE=/Volumes/NVM/Tensor64-Private/rsp-superopt/T-23/profile-engine/profile.dylib \
  python3 -m unittest -v codesign.rsp_superopt.search.test_search
.venv/bin/python codesign/binding_chain_750/lever5/tick_sensitivity.py "$run/TICK.json"
cmp "$run/host-legacy-t75.txt" /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt

# Flag parser must reject contradictory guarded opt-ins/outs:
python3 scripts/build_g3_stream_decoder_v1.py --g3-rsp-gemv-sched --g3-no-rsp-gemv-sched
# Expected nonzero: choose one, not both.
```

The production builder records `g3_runtime.rsp_gemv_schedule` and `g3_runtime.rsp_gemv_paired` in generated manifests. `--g3-no-rsp-gemv-sched` suppresses the **guarded** default w1 only when paired is disabled; paired is unaffected. `--g3-rsp-gemv-legacy` is mandatory for both arms, because unmodified guarded mode already uses the different row-paired overlay.

## Produce a valid matched physical A/B pair

After all unrelated shared-source changes settle, run the production builder **twice** with the *same trained export, checkpoint, architecture, prompt, bank/extents, toolchain and non-GEMV flags*. Example common arguments (the two output roots are separate and must be fresh):

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
private=/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom
ab=/Volumes/NVM/Tensor64-Private/working/b-7bk-lever5-w1-pair-$(date +%Y%m%d-%H%M%S)
common=(--ctx 256 --text-pad 4096 --moe-gap 4:1786048 \
  --trained-export "$private/exp-e1" --trained-checkpoint "$private/final-e1.pt" \
  --g3-architecture "$private/architecture.json" --prompts "$private/chat_prompt.json" \
  --g3-sustained --g3-physical --g3-t75 \
  --g3-sd-extents "$private/bank_extents.json" \
  --g3-rsp-gemv-legacy --g3-no-tile-epilogue)
# A default-off body; special opt-out matters because physical guarded mode enables w1 otherwise.
python3 scripts/build_g3_stream_decoder_v1.py --output-root "$ab/A" \
  "${common[@]}" --g3-no-rsp-gemv-sched --allow-dirty
# B on; only the T-23 schedule is different.
python3 scripts/build_g3_stream_decoder_v1.py --output-root "$ab/B" \
  "${common[@]}" --g3-rsp-gemv-sched --allow-dirty
```

**Build and linkage gates:** both must have successful `make`, generated `g5l2/manifest.json`, 66,715,648-byte ROMs, matching `geometry`, `ffn_data_layout`, `trained_export`, `source_prompts.json`, 128/128 matching host oracle records, and matching bank/extents. A manifest must assert `rsp_gemv_paired=false, rsp_gemv_schedule=false`, B must assert `false,true`. Inspect and compare ROM hashes, and confirm only the RSP `.Lbatch_inner_block` effective machine words differ (apart from checksum/build metadata); do not confuse different build roots or assembly source-line effects for a byte-identical default-off test.

The coding-lane diagnostic scratch `$run/rompair/AB/A-reference.z64` and `B-w1.z64` are identically sized and differ in 563 positions, with input weight payload byte-aligned. They were linked locally after **restoring a pinned, uninstrumented attention header in the staged copy** because a concurrent edit had inserted undefined `G3SA_*` macros. The generated builder stopped before emitting complete manifests. They prove compilation of each controlled assembly body, **not** hardware readiness. They must not be passed to SC64 or the ABBA runner. The `#if 0` exploratory ROM differs substantially from the direct canonical baseline source even though the assembly instructions match, so do not cite that as a full-ROM byte-identity proof.

For a genuine **default-off ROM identity test**, build the same source/model at one output root before and after introducing the optional flag, *both with the flag omitted*, and require identical SHA-256 ROM bytes. A previously committed comparator in lever2 illustrates this method. Source-level fallback identity is already proven by `audit_gemv.py`, not a substitute for the full-ROM test.

## Hardware-owner-only, one exclusive session

The new parameterized `run_abba_physical.py` does not import a hardware interface without `--execute` and refuses missing manifests. It validates SHA-256 of the ROMs, pinned bank, pinned 128-row reference, identical trained inputs, explicit A/B schedule flags, guarded physical mode and T75 sampler. **Do not run until both production builds and preflight succeed.**

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64
trial=/Volumes/NVM/Tensor64-Private/working/b-7bk-lever5-w1-abba-$(date +%Y%m%d-%H%M%S)
# Read-only: no console connection.
python3 codesign/binding_chain_750/lever5/run_abba_physical.py \
  --build-a "$ab/A/g5l2" --build-b "$ab/B/g5l2" --output-root "$trial"
# Hardware-owner seat only after securing the lease, never in this coding lane:
python3 codesign/binding_chain_750/lever5/run_abba_physical.py \
  --build-a "$ab/A/g5l2" --build-b "$ab/B/g5l2" --output-root "$trial" --execute
```

Order is **A1, B1, B2, A2**, with one outer reentrant `sc64_session` and one final park/teardown. The runner invokes the existing `run_sustained_physical.py` per arm; each validates the SD bank and extents, reports 128 exact token IDs and logit CRCs, verifies all 255 stack/heap guards, and stops on any failure. Both arms use the same SFT-A bank SHA `ab2179bc...` and T75 expected SHA `b897aa01...`; no bank upload or reflash is authorized by this brief. Guard-failing ROMs are rejected.

After a successful session, inspect all four `result.json` and guest logs, plus `ABBA_SUMMARY.json`, and compute means and drift with a tool:

```sh
python3 - "$trial/ABBA_SUMMARY.json" <<'PY'
import json,sys,statistics
r={x["run"]:x for x in json.load(open(sys.argv[1]))["runs"]}
assert set(r)=={"A1","B1","B2","A2"}
assert all(x["token_count"]==128 and x["crc_exact"] and x["guards"]==255 for x in r.values())
a=statistics.mean([r[x]["ms_per_token"] for x in ("A1","A2")])
b=statistics.mean([r[x]["ms_per_token"] for x in ("B1","B2")])
print("A_ms",a,"B_ms",b,"B_minus_A_ms",b-a)
print("drift_A2-A1",r["A2"]["ms_per_token"]-r["A1"]["ms_per_token"])
print("drift_B2-B1",r["B2"]["ms_per_token"]-r["B1"]["ms_per_token"])
PY
```

Do not promote w1 if any CRC/guard fails, ROMs have unrelated changes, or control drift approaches the effect. If useful, repeat an independent ABBA session. The pure-body Ares ratio 803/823 is not a physical service ratio; do not treat Tick's estimated RSP/PI utilization or 22% console-vs-Pipe residual as measured isolated hardware counters. Current paired production remains the proper benchmark for **actual** under-750 ms efforts.
