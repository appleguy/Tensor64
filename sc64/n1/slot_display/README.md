# N1 display and expert slot experiment

The December 25 N1 whole decoder reserves **62 permanent expert slots** on every boot. One selector chooses the displayed width and whether the decoder can use 60 or 62 of them. This tests the cost of slot eligibility at fixed placement. Use the same visible display for a 62/60/60/62 comparison. Reset to a clean guest for each arm. Hardware submission and restoration belong to the console operator.

| Selector | Display | Base slots eligible | Active at positions 0, 16, 32, 48 |
| --- | --- | ---: | --- |
| P062 | 320×240 RGB16 padded | 62 | 86, 83, 79, 76 |
| P060 | 320×240 RGB16 padded | 60 | 84, 81, 77, 74 |
| W062 | 640×240 RGB16 | 62 | 86, 83, 79, 76 |
| W060 | 640×240 RGB16 | 60 | 84, 81, 77, 74 |

Both framebuffers use 640×240 allocations. P scans with a 640-byte stride and W with 1,280. The guest displays a static label and a completion screen. It retains the original AUX handler and display code. It provides its own status through VI and text. It has no generic status service, patched workload tag or screenshot packet.

## Build and verify

Use the original `narrow_control` input directory, the matching N64 SDK, and a fresh persistent output directory. The default paths refer to the supplied Mac Pro installation. Set `N1_SOURCE`, `N1_SDK` or `N1_BUILD` in the build host environment to change them. From this source directory on Studio, use the first command only for a new program. The second checks an existing pin. Both run without a console.

```sh
set -o pipefail
python3 -B build.py --pipe | fleet-ssh -C /Volumes/NVM/T64-build mac.local 'python3 -B -'
python3 -B oracle.py --pipe | fleet-ssh -C /Volumes/NVM/T64-build mac.local 'python3 -B -'
```

The builder reads `token.c` and `n1_rsp.h` at commit `7e8d2b177172db1021fbb5d6cf274dadb7cec359` directly from the original build's Git store. That small repository has since reverted the placement instrumentation. The script applies [the slot policy](slots.h) to the original translation unit in memory. It uses the existing generated headers, AUX and four RSP objects. The SDK supplies the compiler flags, linker script, symbol generator and load-image tools. ELF compression is off. The original model, program and repository stay unchanged.

`composition.json` pins the linked program, original payload, build inputs and all four logical hashes. The builder computes each logical hash by streaming the following bytes into `zhash -`. It leaves only the small executable and build outputs.

1. Start with `n1_slots.z64` and zero-fill through file offset `0x17fffb` inclusive.
2. At `0x17fffc`, emit exactly four ASCII selector bytes in the order shown above. The guest reads the word over PI at `0x1017fffc`.
3. Append the original `token-rom.z64` bytes in `[0x180000, 0x3d07800)`. The existing USB-safe remaps, weights, prompt and row log all lie in that range.

## Readout

Compare `VI`, `KEPT`, `PLACE`, `SLOTS` and the four `SLOT_MAP` lines before scoring an arm. Addresses may change after a relink. At fixed program bytes the allocations and VI origin should agree. The `KEPT` count is the physical slot allocation. For the 60 arms the first 60 addresses stay unchanged and logical slot 60 uses the highest borrowed KV slice, formerly logical 62. A slot spans 41,312 bytes. Borrowed starts descend from `first = hi - 41312`. The live borrowed region is `[lo, hi)`, with `hi = kv + 0x120000` and `lo = hi - borrowed * 41312`. The original `slots_at` and `slots_for` reduce eligibility when a new block of 16 history positions becomes live. The previous step can already plan for this boundary. All dense staging ends before permanent slot 60.

The original `T` lines contain all 64 greedy IDs and CRCs of 2,048 FP32 logits each. Score positions 6–63 using `B.token_ticks / 46875` in ms. The bracket includes `n1_step`, PI disarm and the SD error check. It ends before the logit CRC, reports and waits. Keep `P` elapsed waits, `B.dma_ticks` aggregate loader service, `B.busy_ticks`, bytes and bursts separate. Those intervals can overlap. The historical untimed `XINIT` still reads its 2,048-sector pool. With `X_SECT=0` the diagnostic issues no extra sectors inside the tokens. Native Engram reads still run. A good completion has `S,err=none,steps=58`, a zero `XS` record, `STATUS,N1_DISPLAY_SLOTS,passed` and `SAVE_DMA_COMPLETE,DONE`. The last marker alone also occurs on setup errors.

The [host test](oracle.py) checks the original placement helpers and the new selector under ASan/UBSan. The [scalar oracle](oracle.c) maps the original payload read-only. It selects the original scalar decoder's paired-row W4 path, decodes the interleaved W8 head and verifies each requested Engram row against the embedded replay stream. All 64 IDs and CRCs are compared to both P and both W historical logs. This verifies host arithmetic, address calculations and linked timing boundaries. Execution of the new VR4300 and RSP code, on-console placement, display and latency require a separate capture.

Author · profiler_recovery · Codex GPT-6 · 01a2b64e-9307-7462-a16a-0df2596cc5d5 · trial-half-086.321.6
