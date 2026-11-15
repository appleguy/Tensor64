# D640 E10 stack-paint + SD-rows console run (b-a7fo.1)

Prereqs (all must hold before taking the SC64 lock):
1. RSP D640 kernels landed (Web ticket a05126 or Terra lane) and a D640 build with them; ares exact-output host tests pass.
2. ROM: D640 E10 sustained physical, --g3-sustained --g3-physical --g3-t75 --g3-ring-regions --g3-stack-paint --g3-rows-on-sd, --moe-gap 4:5236544 (hint from the first pass; reconfirm after the kernels change .text). Last build: /Volumes/NVM/Tensor64-Private/working/d640-synth build_e10_sd4/g5l2, 66,813,952 B, must end <= 0x3FE0000 and no extent across 0x3800000.
3. SD card (raw sectors, no filesystem):
   - bank at LBA 8192 (sol11 bank, 429,504,512 B for the synth E10 bank; same size as the card's current bank).
   - rows (g3_rows.bin, 340 B/row at D640, 16384 rows = 5,570,560 B) at LBA 1048576 = byte offset 512 MiB. The card must be at least 512 MiB + 5.6 MB (about 0.55 GiB); the current bank occupies only up to about 434 MB, so the rows extent is a separate write.
   - Write and verify: sd_rows_card.py device ROWS /dev/rdiskN --yes [--bank BANK], then sd_rows_card.py verify ROWS /dev/rdiskN (0 mismatches; two-sector rows included). Physical card removal/insert is an owner action.
4. Expected output: use the D640 random-init export prediction (not seed2-prediction.txt, that is D512). Generate it with the host oracle for the synth export (/Volumes/NVM/Tensor64-Private/working/d640-synth/e10).

Run (hold the SC64 lock only for the run; sc64_session wait_timeout=3600):
python3 benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py --build <D640 build>/g5l2 --verify-rom <sd verify ROM for the new bank> --bank <bank> --bank-sha256 <sha> --expected <D640 prediction> --output <results dir>/raw-N --verify-timeout 1200 --wait-timeout 3600 --hold-timeout 3600
Pass: 128 token IDs and logit CRCs match; the stack-paint line gives peak stack and guard margin. Then park the console and release the lock.
Reject: any mismatch, or stack-paint guard hit; report the numbers and stop (two failed rebuilds or runs: stop and comment).

Card is exFAT (part@2048, spc=256). D640 bank /tensor64/d640-e10-synth.bin extent [[3771392,838876]]; rows LBA 8388608 (build `--g3-sd-rows-lba 8388608`, sd_rows_card `--rows-lba 8388608 --guard-lba ...`), already written. Old bank at LBA 414208..1253119: do not touch. See D640_E10_RUN_PREP.md pass 6.
