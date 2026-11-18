# Falcon W8: offline acceptance for an independently supplied TestFS capture

Lane 957 stays held (b-5fbif.19). This is a consumer for future evidence,
not permission to launch Ares or touch the console. No earlier incomplete
capture has become a result.

Use `scripts/audit_falcon_w8_testfs.py` for the 32-token TestFS candidate
from `440b13f84`. It requires independently pinned SHA-256 values for ROM,
SRAM and a native oracle containing **exactly 32 rows**. For the retained
one-token-prompt diagnostic use `--context 64 --max-prompt 1`. The run
owner must bind the ROM and matching native W8 oracle to the same bank,
prompt selector/truncation and numeric build contract before comparison.
SRAM carries neither a ROM hash nor the input token IDs: the checker cannot
independently recover those associations. Record the external run-to-ROM
and oracle provenance alongside its output; checked digests alone do not
constitute that receipt.

Exit 0 requires all IDs and logits CRCs exact, with a single TestFS marker,
matching init, indices 0..31 in order and a single exact successful DONE
after the last row. Exit 1 reports the first mismatch from a complete
capture. Exit 2 writes no JSON for invalid/incomplete evidence, including an
oversized oracle, ambiguous DONE or a torn last line. Save to a scratch
receipt and promote only after status 0 and provenance checks; never
pre-create the canonical Beads result file. Passing the one-token diagnostic
does not cover an untruncated prompt, decoded piece bytes, physical raw SD
or console parity/latency. No changes to the held branch were made.
