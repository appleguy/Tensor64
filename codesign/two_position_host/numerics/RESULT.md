# b-wza2 one-position CPU numerical comparison

On 2026-11-13 the recovered checkpoint's ordinary INT4 QAT/q15 trainer forward
and the actual archived host C decoder were run on the same pinned 128-token
prompt, starting from their respective reset states. At position 127 (input
ID 6), the full 16,384 raw logits differed by maximum absolute 0.04595565796
and mean absolute 0.00908543574. Both raw argmaxes were ID 468; the trainer's
first-to-second margin was 1.87932110. The C logits' big-endian float CRC32 was
`9e56d48b`, the previously recorded first T75-step logit CRC. This anchors the
instrumented C raw output to that saved replay; it is not a new T75 selection
comparison. All positions leading up to this measurement received identical
prompt IDs, but equality of the two internal states was not established. This
single output is not a parity result, a free-running trajectory comparison, or
an N64 measurement.

The first identified obstacle to reusing the existing greedy comparison for the
requested T75 trajectory is its feedback: `scripts/g3_cpu_equivalence.py`
feeds `e_step`'s raw argmax, while the archived host calls `t64_t75_select`
on signed Q6 accumulators and observes all prompt and committed output IDs.
The trainer logits cannot simply be cast to Q6: the sampler contract requires
the rank-head's actual integer accumulators, before the shared scale. The
comparison here deliberately uses ordinary trainer QAT, not the optional partial
CPU G3 arithmetic reference, and does not call it runtime-equivalent.

[compare_one.py](compare_one.py) reuses the existing teacher-forced C oracle
and validates checkpoint/export/build binding, the prompt binary, the bank,
the host assets, and reconstructed full weights and experts before execution.
The C oracle computes heads at all 128 prompt positions; only the last is
compared to the full-prompt trainer forward. It writes raw arrays and the
instrumented executable into a new mode-0700 private directory. The successful
run took 64.16 seconds with four CPU threads, exited 0, and was checked after
completion; no fixed wall-clock timeout was imposed on that run. No GPU,
console, emulator, or server was used. The first launch failed at import due to
an installed `scripts` namespace; the second failed compilation because a
relative build path produced broken source symlinks. The final tool resolves
both problems. The failed private build output is retained separately.

[Result JSON](result.json) pins the checkpoint, architecture, export, bank,
prompt, archived build manifest, tool and reference tool hashes, plus Python,
NumPy and PyTorch versions. Source checkout HEAD was
`e7f23c4d25536dc95bde972ec2d093da031644da`; compiler was Apple clang 21.0.0
`clang-2100.4.1.1`, with `-O2 -fno-fast-math -ffp-contract=off` and the
geometry flags in the reference tool. Archived `e2e_core.c` SHA-256 is
`356680d05ca11b71482f0486b5a5d9fedfb84f8b1da5c02e9e911ee975111377`, and
`host_engram_replay.c` SHA-256 is
`0e0f5138b16fcf892a3727f9164309457f5189eb708eca8dc2389d6bbabf2f7c`.
Raw arrays and generated source remain private at
`/Volumes/NVM/Tensor64-Private/working/b-wza2-one-position-20261113-v2/`.
The existing bank and checkpoint were opened read-only.

Reproduce using the arguments below and a fresh private output path. For a hard
wall-clock bound, run the command under a process-group watchdog that kills the
whole group on timeout; interrupted files are incomplete evidence.

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH="$PWD" \
  /opt/homebrew/bin/python3.11 codesign/two_position_host/numerics/compare_one.py \
  --checkpoint /Volumes/Vault/Agentic/Tensor64/working/b-vi34-sft-rom/final-e1.pt \
  --architecture /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/architecture.json \
  --export /Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/exp-e1 \
  --build codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2 \
  --out /Volumes/NVM/Tensor64-Private/working/NEW-PRIVATE-DIRECTORY
```

A subsequent T75 comparison needs capture of both models' actual Q6 head
accumulators, identical initial seen sets and committed tokens, and per-step
numeric/state diagnostics; an independently free-running comparison must stop
or explicitly separate measurements when the token sequences diverge.
