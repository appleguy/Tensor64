# Wave 2 of Tensor64 Lead tasks. Run from this directory with the Paperclip env: python3 make_tasks_wave2.py
# Creates children of SCO-127. Review before running; each call is one cross-issue write.
import json,subprocess,os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
SRC="0e203cd5-d2fc-47c3-b162-0fc73d557513"; CW="48dd89eb-e5d3-49f3-a290-7a268841d97f"
def ov(m,e): return {"adapterConfig":{"model":m,"modelReasoningEffort":e}}
COMMON=open(HERE+"/common_footer.txt").read()
tasks=[
dict(key="C1",assignee=SRC,ov=ov("gpt-6-luna","xhigh"),priority="high",
title="Strict-tier fit: candidate-pinned exporter manifest and ELF/linker map for the rank-128 MoE+Engram student (HOST)",
desc="""Goal: replace ANALYTIC placeholders in `strict_rdram_ledger.py` (workspace `/Volumes/NVM/Paperclip/workspaces/tensor64`, outputs `strict_rdram_ledger_output.json`, candidates `strict_rdram_candidates.json`) with pinned terms for the candidate in `experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json`.
Known: strict budget 7,597,480 B; all 8 matrix cells over; closest overall +20,976 B; closest that keeps 256-token hot KV +369,136 B before unresolved allocations (candidate ELF/linker sections, heap/allocator, stack and safety margin, activation lifetimes, Engram-v2 K/V storage, streamed-head DMA staging and padding, tokenizer tables/IO buffers/telemetry/framebuffer, aliasing evidence). The draft sets `use_engram=false` while the champion additive matrix assumes Engram on: reconcile and pin both.
Work: (1) pin config + exporter hashes and make them agree on use_engram, vocabulary, head ABI, context, tensors; (2) build the N64 candidate ELF (toolchain per `tensor64-build-ares`/libdragon skills) or, if not buildable, state the exact blocker; extract section sizes and alignments; (3) trace allocations/lifetimes in `benchmarks/n64/t64_arena.c`/`model_residency.c` and list live bytes per phase; (4) feed the ledger and report the resulting fit position with every term source-pinned or marked unresolved. Never call a candidate 'fits' unless total aligned peak <= 7,597,480 B with all terms pinned."""+COMMON),
dict(key="C2",assignee=SRC,ov=ov("gpt-6.1-sol","high"),priority="high",
title="Strict-tier fit levers: rank and test-cost every lever that could close the 369,136 B gap (ANALYTIC to HOST)",
desc="""Using `strict_rdram_ledger_output.json` and the architecture draft, enumerate and rank levers (smaller KV precision, context 192/128, rank-64 head, expert slab size and single-buffer staging, Engram table residency, code size, heap policy, tokenizer table packing, framebuffer/VI-off, aliasing of scratch with PI staging). For each: bytes saved (with the formula and source), quality risk (what would have to be re-trained or re-measured), throughput risk (extra PI/SP traffic), and the cheapest experiment that verifies it. Output the 3 candidate configurations with the best chance of a real strict fit and a preregistered verification plan. Do not claim a fit; mark unresolved terms. Feed the findings into the Pro prompt on strict-tier levers (Lead will write it)."""+COMMON),
dict(key="A5",assignee=SRC,ov=ov("gpt-6-luna","xhigh"),priority="medium",
title="RDRAM matched row-hit/row-conflict kernel and external Count-clock calibration: host build and preregistration (no console)",
desc="""Settle the discrepancy between the 3.77-tick/pair row-conflict estimate and the ~80.6 ns/access geometry delta by designing a matched row-hit vs row-conflict kernel for `benchmarks/n64/rdram_geometry_probe/` (one writer; coordinate with SCO-132 which edits the same directory: sequence after it or use a separate build mode and file). Add external Count-clock calibration reporting raw ticks. Deliver ROM build, host tests, strict parser/verifier updates, preregistration with predictions (Tick if it covers the feature), stop rules, and the exact Lead run command. The Lead runs the ROM; this task authorizes no console, SC64, upload or reset."""+COMMON),
dict(key="K3",assignee=SRC,ov=ov("gpt-6-luna","xhigh"),priority="high",
title="Teacher quality: LFM2.5-8B-A1B and 24B-A2B Base vs Lightning on the frozen Stage A panel (bits per byte, UNCLEAN)",
desc="""Measure teacher bits-per-byte on the frozen Stage A panel (and the unflagged subset) for LFM2.5-8B-A1B-Base, LFM2.5-24B-A2B-Base (highest precision that fits) and, if the Lightning quant is available on WRX, Lightning, with the shared-byte scorer (`experiments/teacher_transfer_v1/shared_byte_bpb.py`). Report per-source breakdown, throughput, VRAM, and the quant loss vs BF16 for the 24B. This sets which teacher the KD pair uses and whether the larger teacher is worth its cost. GPU job: needs the CEO's fresh admission (SCO-136). Coordinate with SCO-139 (same models; share the qualified inference path, do not duplicate downloads) and never score the lockbox role."""+COMMON),
]
for t in tasks:
    spec={"title":t["title"],"description":t["desc"],"assigneeAgentId":t["assignee"],"priority":t["priority"],"assigneeAdapterOverrides":t["ov"]}
    json.dump(spec,open(f"/tmp/task_{t['key']}.json","w"))
    r=subprocess.run(["python3",HERE+"/mk_issue.py",f"/tmp/task_{t['key']}.json"],capture_output=True,text=True)
    print(t["key"],r.stdout.strip(),r.stderr.strip()[:200])
