# V6 guest build · ax-link1184

This reproduces the December 31 r8 guest ax-gpx1184 registered at db860d152.
The original trial injected the gap at link time. Use the ax-link1184 flags
below with 29bfa86ab or later. Its ROM and symbol map matched the trial exactly.
Use joint_wave_build.py with T64_Q6D_PAIR=1 and the generated T64_V8_LOOKUP header.
Supply the table-48 bundle and layout, tight read order, and fixed opening.
Use fresh paths for the link map, output directory and ROM preload plan. Reusing
the previous link map can leave the old ROM in place.

```sh
python3 -B joint_wave_build.py --usb bounded_usb.py \
  --bundle "$bundle" --layout "$layout" --link-map "$map" --output "$out" --scout \
  --read-order "$order" --sd100 --rsp --landings 8 --act-table --fast-loops \
  --early 56 --pages 6 --overlap --preview 19491328 --trim --ahead 3 --late \
  --value-rsp --lean --quick --join --short-index --stream 48:0x11b40000:28 \
  --sdram-free 280724 --last 96 --fast-rows --pack-dense --fit-landings \
  --shift-data 224 --rows-early --wide-router --prompt-queue --keep-angles \
  --beside --quick-exp --flow --direct-experts --quick-folds --short-chores \
  --band-loop 5 --spans 4 --value-inline --opening "$opening" --claim-lines \
  --down-fast --down-guard --alternate-experts --page-order --pair-q4 --q4-fast \
  --rows-gaps 1 --rom-preload "$plan" --sd-retry --fast-scan --first-cpu-inline \
  --two-blocks --history-room --prompt-span --slab-pairs --tile-tail --latency 18 \
  --step-gap 1184
```

The gap after `vq_step` uses 1,184 bytes of the original 1,408 bytes of padding.
The latency setting applies to payload reads at PWD 0. Boot and control
accesses keep their original timing. Use the final linked map. For this build the primary buffer starts at
`0x80083b00` and BSS ends at `0x80725e10`. The same padding can produce
different addresses after code changes.

Classify the guest by the ROM line in its report. Cold has `there=0,experts=0`.
Preloaded has `there=1,experts=288`. A soft reset can leave a partial preload.
The guest reports terminal text unbatched, after the timed reply.

Author · t64-kernels-astra · Codex GPT-6 · 01a2cdb4-f4e2-7dc1-a290-b1e2b71aa418
